"""
Generate a self-contained option OI dashboard from the SQLite tracker DB.

The dashboard intentionally avoids third-party frontend dependencies so it can
run in the same lightweight environment as the IB tracker scripts.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_DB_PATH = "daily_option_oi.sqlite"
DEFAULT_OUTPUT_PATH = "oi_dashboard.html"


def _empty_snapshots() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "snapshot_date",
            "snapshot_timestamp",
            "symbol",
            "expiration",
            "strike",
            "right",
            "open_interest",
            "option_volume",
            "implied_vol",
            "bid",
            "ask",
            "last",
            "underlying_price",
        ]
    )


def _load_snapshots(db_path: Path) -> pd.DataFrame:
    if not db_path.exists():
        return _empty_snapshots()

    with sqlite3.connect(db_path) as conn:
        table_exists = conn.execute(
            """
            SELECT 1
            FROM sqlite_master
            WHERE type = 'table' AND name = 'oi_snapshots'
            """
        ).fetchone()
        if not table_exists:
            return _empty_snapshots()

        snapshots = pd.read_sql_query(
            """
            SELECT
                snapshot_date,
                snapshot_timestamp,
                symbol,
                expiration,
                strike,
                right,
                open_interest,
                option_volume,
                implied_vol,
                bid,
                ask,
                last,
                underlying_price
            FROM oi_snapshots
            ORDER BY snapshot_date, symbol, expiration, strike, right
            """,
            conn,
        )

    if snapshots.empty:
        return _empty_snapshots()

    for column in ["strike", "open_interest", "option_volume", "implied_vol", "bid", "ask", "last", "underlying_price"]:
        snapshots[column] = pd.to_numeric(snapshots[column], errors="coerce")
    return snapshots


def _load_runs(db_path: Path) -> pd.DataFrame:
    if not db_path.exists():
        return pd.DataFrame(columns=["started_at", "finished_at", "symbols", "status", "message", "report_path"])

    with sqlite3.connect(db_path) as conn:
        table_exists = conn.execute(
            """
            SELECT 1
            FROM sqlite_master
            WHERE type = 'table' AND name = 'tracker_runs'
            """
        ).fetchone()
        if not table_exists:
            return pd.DataFrame(columns=["started_at", "finished_at", "symbols", "status", "message", "report_path"])

        return pd.read_sql_query(
            """
            SELECT started_at, finished_at, symbols, status, message, report_path
            FROM tracker_runs
            ORDER BY started_at DESC
            LIMIT 20
            """,
            conn,
        )


def _to_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    clean = frame.where(pd.notna(frame), None)
    return clean.to_dict(orient="records")


def _latest_previous_dates(snapshots: pd.DataFrame) -> tuple[str | None, str | None]:
    dates = sorted(str(value) for value in snapshots["snapshot_date"].dropna().unique())
    if not dates:
        return None, None
    previous = dates[-2] if len(dates) > 1 else None
    return dates[-1], previous


def _symbol_summary(snapshots: pd.DataFrame, latest_date: str | None, previous_date: str | None) -> pd.DataFrame:
    if snapshots.empty or latest_date is None:
        return pd.DataFrame()

    latest = snapshots[snapshots["snapshot_date"] == latest_date].copy()
    summary = (
        latest.groupby("symbol", as_index=False)
        .agg(
            total_oi=("open_interest", "sum"),
            call_oi=("open_interest", lambda values: values[latest.loc[values.index, "right"].eq("C")].sum()),
            put_oi=("open_interest", lambda values: values[latest.loc[values.index, "right"].eq("P")].sum()),
            contracts=("open_interest", "size"),
            underlying_price=("underlying_price", "max"),
        )
        .sort_values("total_oi", ascending=False)
    )

    if previous_date is not None:
        previous = snapshots[snapshots["snapshot_date"] == previous_date]
        previous_summary = previous.groupby("symbol", as_index=False).agg(previous_total_oi=("open_interest", "sum"))
        summary = summary.merge(previous_summary, on="symbol", how="left")
    else:
        summary["previous_total_oi"] = None

    summary["oi_change"] = summary["total_oi"] - summary["previous_total_oi"]
    summary["put_call_ratio"] = summary["put_oi"] / summary["call_oi"].replace(0, pd.NA)
    return summary


def _expiration_summary(snapshots: pd.DataFrame, latest_date: str | None) -> pd.DataFrame:
    if snapshots.empty or latest_date is None:
        return pd.DataFrame()

    latest = snapshots[snapshots["snapshot_date"] == latest_date].copy()
    grouped = latest.groupby(["symbol", "expiration", "right"], as_index=False).agg(open_interest=("open_interest", "sum"))
    pivot = grouped.pivot_table(
        index=["symbol", "expiration"],
        columns="right",
        values="open_interest",
        aggfunc="sum",
        fill_value=0,
    ).reset_index()
    for column in ["C", "P"]:
        if column not in pivot.columns:
            pivot[column] = 0
    pivot = pivot.rename(columns={"C": "call_oi", "P": "put_oi"})
    pivot["total_oi"] = pivot["call_oi"] + pivot["put_oi"]
    pivot["put_call_ratio"] = pivot["put_oi"] / pivot["call_oi"].replace(0, pd.NA)
    return pivot.sort_values(["symbol", "expiration"]).reset_index(drop=True)


def _walls_summary(snapshots: pd.DataFrame, latest_date: str | None) -> pd.DataFrame:
    if snapshots.empty or latest_date is None:
        return pd.DataFrame()

    latest = snapshots[snapshots["snapshot_date"] == latest_date].copy()
    strike_totals = (
        latest.groupby(["symbol", "expiration", "strike", "right"], as_index=False)
        .agg(open_interest=("open_interest", "sum"))
        .sort_values(["symbol", "expiration", "right", "open_interest"], ascending=[True, True, True, False])
    )
    rows = []
    for (symbol, expiration), group in strike_totals.groupby(["symbol", "expiration"]):
        calls = group[group["right"] == "C"].sort_values("open_interest", ascending=False)
        puts = group[group["right"] == "P"].sort_values("open_interest", ascending=False)
        call_wall = calls.iloc[0] if not calls.empty else None
        put_wall = puts.iloc[0] if not puts.empty else None
        rows.append(
            {
                "symbol": symbol,
                "expiration": expiration,
                "call_wall": None if call_wall is None else call_wall["strike"],
                "call_wall_oi": None if call_wall is None else call_wall["open_interest"],
                "put_wall": None if put_wall is None else put_wall["strike"],
                "put_wall_oi": None if put_wall is None else put_wall["open_interest"],
            }
        )
    return pd.DataFrame(rows).sort_values(["symbol", "expiration"]).reset_index(drop=True)


def _strike_summary(snapshots: pd.DataFrame, latest_date: str | None) -> pd.DataFrame:
    if snapshots.empty or latest_date is None:
        return pd.DataFrame()

    latest = snapshots[snapshots["snapshot_date"] == latest_date].copy()
    grouped = latest.groupby(["symbol", "expiration", "strike", "right"], as_index=False).agg(open_interest=("open_interest", "sum"))
    pivot = grouped.pivot_table(
        index=["symbol", "expiration", "strike"],
        columns="right",
        values="open_interest",
        aggfunc="sum",
        fill_value=0,
    ).reset_index()
    for column in ["C", "P"]:
        if column not in pivot.columns:
            pivot[column] = 0
    pivot = pivot.rename(columns={"C": "call_oi", "P": "put_oi"})
    pivot["total_oi"] = pivot["call_oi"] + pivot["put_oi"]
    return pivot.sort_values(["symbol", "expiration", "strike"]).reset_index(drop=True)


def _trend_summary(snapshots: pd.DataFrame) -> pd.DataFrame:
    if snapshots.empty:
        return pd.DataFrame()

    trend = (
        snapshots.groupby(["snapshot_date", "symbol", "right"], as_index=False)
        .agg(open_interest=("open_interest", "sum"))
        .pivot_table(index=["snapshot_date", "symbol"], columns="right", values="open_interest", aggfunc="sum", fill_value=0)
        .reset_index()
    )
    for column in ["C", "P"]:
        if column not in trend.columns:
            trend[column] = 0
    trend = trend.rename(columns={"C": "call_oi", "P": "put_oi"})
    trend["total_oi"] = trend["call_oi"] + trend["put_oi"]
    return trend.sort_values(["symbol", "snapshot_date"]).reset_index(drop=True)


def build_dashboard_payload(db_path: Path) -> dict[str, Any]:
    snapshots = _load_snapshots(db_path)
    runs = _load_runs(db_path)
    latest_date, previous_date = _latest_previous_dates(snapshots)
    symbols = sorted(str(value) for value in snapshots["symbol"].dropna().unique()) if not snapshots.empty else []
    expirations = sorted(str(value) for value in snapshots["expiration"].dropna().unique()) if not snapshots.empty else []

    return {
        "dbPath": str(db_path.resolve()),
        "latestDate": latest_date,
        "previousDate": previous_date,
        "symbols": symbols,
        "expirations": expirations,
        "symbolSummary": _to_records(_symbol_summary(snapshots, latest_date, previous_date)),
        "expirationSummary": _to_records(_expiration_summary(snapshots, latest_date)),
        "walls": _to_records(_walls_summary(snapshots, latest_date)),
        "strikes": _to_records(_strike_summary(snapshots, latest_date)),
        "trend": _to_records(_trend_summary(snapshots)),
        "runs": _to_records(runs),
    }


HTML_TEMPLATE = (
    r"""<!doctype html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Option OI Dashboard</title>
  <style>
    :root {
      --ink: #17201b;
      --muted: #5f6f66;
      --paper: #f6f3ea;
      --panel: #fffdf7;
      --line: #d8d1bd;
      --call: #177245;
      --put: #bc3b35;
      --accent: #225e88;
      --gold: #b7861b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      color: var(--ink);
      background:
        linear-gradient(135deg, rgba(34, 94, 136, 0.11), transparent 34%),
        linear-gradient(225deg, rgba(183, 134, 27, 0.13), transparent 30%),
        var(--paper);
      font-family: "Aptos", "Segoe UI", "Noto Sans TC", sans-serif;
    }
    header {
      padding: 28px clamp(18px, 4vw, 48px) 16px;
      border-bottom: 1px solid var(--line);
    }
    h1 {
      margin: 0;
      font-size: clamp(28px, 4vw, 48px);
      line-height: 1.05;
      letter-spacing: 0;
    }
    .subhead {
      display: flex;
      flex-wrap: wrap;
      gap: 10px 18px;
      margin-top: 12px;
      color: var(--muted);
      font-size: 14px;
    }
    main {
      padding: 22px clamp(18px, 4vw, 48px) 48px;
    }
    .toolbar {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: end;
      margin-bottom: 18px;
      padding-bottom: 18px;
      border-bottom: 1px solid var(--line);
    }
    label {
      display: grid;
      gap: 6px;
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }
    select, input {
      min-width: 170px;
      height: 38px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: var(--panel);
      color: var(--ink);
      padding: 0 10px;
      font: inherit;
    }
    .metrics {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
      margin: 18px 0;
    }
    .metric, .panel {
      background: color-mix(in srgb, var(--panel) 88%, white);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: 0 12px 30px rgba(23, 32, 27, 0.07);
    }
    .metric {
      padding: 14px;
      min-height: 92px;
    }
    .metric span {
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }
    .metric strong {
      display: block;
      margin-top: 10px;
      font-size: clamp(22px, 2.7vw, 34px);
      line-height: 1;
    }
    .grid {
      display: grid;
      grid-template-columns: minmax(0, 1.15fr) minmax(340px, 0.85fr);
      gap: 14px;
      align-items: start;
    }
    .panel {
      overflow: hidden;
    }
    .panel h2 {
      margin: 0;
      padding: 14px 16px;
      font-size: 18px;
      border-bottom: 1px solid var(--line);
    }
    .panel-body {
      padding: 14px 16px 16px;
    }
    .chart {
      width: 100%;
      min-height: 280px;
      display: block;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }
    th, td {
      padding: 9px 8px;
      border-bottom: 1px solid color-mix(in srgb, var(--line) 70%, transparent);
      text-align: right;
      white-space: nowrap;
    }
    th:first-child, td:first-child,
    th:nth-child(2), td:nth-child(2) { text-align: left; }
    th {
      color: var(--muted);
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }
    .table-wrap {
      max-height: 420px;
      overflow: auto;
    }
    .call { color: var(--call); font-weight: 700; }
    .put { color: var(--put); font-weight: 700; }
    .muted { color: var(--muted); }
    .empty {
      padding: 36px 18px;
      color: var(--muted);
      text-align: center;
    }
    @media (max-width: 980px) {
      .metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .grid { grid-template-columns: 1fr; }
    }
    @media (max-width: 560px) {
      .metrics { grid-template-columns: 1fr; }
      select, input { width: 100%; min-width: 0; }
      .toolbar { align-items: stretch; }
      label { width: 100%; }
      th, td { padding: 8px 6px; }
    }
  </style>
</head>
<body>
  <header>
    <h1>Option OI Dashboard</h1>
    <div class="subhead">
      <span id="dateLine"></span>
      <span id="dbLine"></span>
    </div>
  </header>
  <main>
    <section class="toolbar" aria-label="Dashboard filters">
      <label>Symbol<select id="symbolFilter"></select></label>
      <label>Expiration<select id="expirationFilter"></select></label>
      <label>Search Strike<input id="strikeSearch" type="search" placeholder="400, 435, 440"></label>
    </section>
    <section class="metrics" id="metrics"></section>
    <section class="grid">
      <article class="panel">
        <h2>Daily OI Trend</h2>
        <div class="panel-body"><svg id="trendChart" class="chart" role="img"></svg></div>
      </article>
      <article class="panel">
        <h2>Wall Map</h2>
        <div class="table-wrap"><table id="wallTable"></table></div>
      </article>
      <article class="panel">
        <h2>Expiration Summary</h2>
        <div class="table-wrap"><table id="expirationTable"></table></div>
      </article>
      <article class="panel">
        <h2>Strike OI</h2>
        <div class="table-wrap"><table id="strikeTable"></table></div>
      </article>
      <article class="panel">
        <h2>Tracker Runs</h2>
        <div class="table-wrap"><table id="runTable"></table></div>
      </article>
    </section>
  </main>
  <script id="dashboard-data" type="application/json">__DASHBOARD_PAYLOAD__</script>
  <script>
    const data = JSON.parse(document.getElementById("dashboard-data").textContent);
    const fmt = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
    const fmt2 = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });

    const state = { symbol: "ALL", expiration: "ALL", strike: "" };
    const els = {
      symbol: document.getElementById("symbolFilter"),
      expiration: document.getElementById("expirationFilter"),
      strike: document.getElementById("strikeSearch"),
      metrics: document.getElementById("metrics"),
      trend: document.getElementById("trendChart"),
      walls: document.getElementById("wallTable"),
      expirations: document.getElementById("expirationTable"),
      strikes: document.getElementById("strikeTable"),
      runs: document.getElementById("runTable"),
    };

    document.getElementById("dateLine").textContent =
      `Latest snapshot: ${data.latestDate || "no data"} · Previous: ${data.previousDate || "none yet"}`;
    document.getElementById("dbLine").textContent = data.dbPath;

    function number(value, decimals = 0) {
      if (value === null || value === undefined || Number.isNaN(Number(value))) return "-";
      return decimals ? fmt2.format(Number(value)) : fmt.format(Number(value));
    }

    function fillSelect(select, values, allLabel) {
      select.innerHTML = "";
      const all = document.createElement("option");
      all.value = "ALL";
      all.textContent = allLabel;
      select.appendChild(all);
      values.forEach((value) => {
        const option = document.createElement("option");
        option.value = String(value);
        option.textContent = String(value);
        select.appendChild(option);
      });
    }

    function filtered(rows, includeExpiration = true) {
      return rows.filter((row) => {
        if (state.symbol !== "ALL" && row.symbol !== state.symbol) return false;
        if (includeExpiration && state.expiration !== "ALL" && row.expiration !== state.expiration) return false;
        if (state.strike && row.strike !== undefined && !String(row.strike).includes(state.strike)) return false;
        return true;
      });
    }

    function sum(rows, key) {
      return rows.reduce((total, row) => total + (Number(row[key]) || 0), 0);
    }

    function renderMetrics() {
      const rows = filtered(data.strikes);
      const walls = filtered(data.walls);
      const total = sum(rows, "total_oi");
      const calls = sum(rows, "call_oi");
      const puts = sum(rows, "put_oi");
      const strongest = walls.slice().sort((a, b) => (Number(b.call_wall_oi) || 0) - (Number(a.call_wall_oi) || 0))[0];
      const cards = [
        ["Total OI", number(total)],
        ["Call / Put OI", `${number(calls)} / ${number(puts)}`],
        ["Put Call Ratio", calls ? number(puts / calls, 2) : "-"],
        ["Strongest Call Wall", strongest ? `${strongest.symbol} ${strongest.expiration} @ ${number(strongest.call_wall)}` : "-"],
      ];
      els.metrics.innerHTML = cards.map(([label, value]) => `<div class="metric"><span>${label}</span><strong>${value}</strong></div>`).join("");
    }

    function renderTable(el, columns, rows, emptyText = "No data") {
      if (!rows.length) {
        el.innerHTML = `<tbody><tr><td class="empty">${emptyText}</td></tr></tbody>`;
        return;
      }
      const head = `<thead><tr>${columns.map((col) => `<th>${col.label}</th>`).join("")}</tr></thead>`;
      const body = rows.map((row) => {
        return `<tr>${columns.map((col) => {
          const raw = row[col.key];
          const value = col.format ? col.format(raw, row) : raw;
          const cls = col.className ? ` class="${col.className(raw, row)}"` : "";
          return `<td${cls}>${value ?? "-"}</td>`;
        }).join("")}</tr>`;
      }).join("");
      el.innerHTML = `${head}<tbody>${body}</tbody>`;
    }

    function renderTrend() {
      const rows = data.trend.filter((row) => state.symbol === "ALL" || row.symbol === state.symbol);
      if (!rows.length) {
        els.trend.innerHTML = `<text x="50%" y="50%" text-anchor="middle" fill="#5f6f66">No trend data</text>`;
        return;
      }
      const width = Math.max(520, els.trend.clientWidth || 720);
      const height = 280;
      const pad = { left: 52, right: 22, top: 18, bottom: 42 };
      els.trend.setAttribute("viewBox", `0 0 ${width} ${height}`);
      const dates = [...new Set(rows.map((row) => row.snapshot_date))].sort();
      const maxY = Math.max(1, ...rows.map((row) => Number(row.total_oi) || 0));
      const x = (date) => pad.left + (dates.indexOf(date) / Math.max(1, dates.length - 1)) * (width - pad.left - pad.right);
      const y = (value) => height - pad.bottom - ((Number(value) || 0) / maxY) * (height - pad.top - pad.bottom);
      const symbols = [...new Set(rows.map((row) => row.symbol))].sort();
      const colors = ["#225e88", "#b7861b", "#177245", "#bc3b35", "#6f5c9b"];
      const paths = symbols.map((symbol, index) => {
        const points = rows.filter((row) => row.symbol === symbol).sort((a, b) => a.snapshot_date.localeCompare(b.snapshot_date));
        const d = points.map((point, pointIndex) => `${pointIndex ? "L" : "M"} ${x(point.snapshot_date)} ${y(point.total_oi)}`).join(" ");
        const circles = points.map((point) => `<circle cx="${x(point.snapshot_date)}" cy="${y(point.total_oi)}" r="3.5" fill="${colors[index % colors.length]}"><title>${symbol} ${point.snapshot_date}: ${number(point.total_oi)}</title></circle>`).join("");
        return `<path d="${d}" fill="none" stroke="${colors[index % colors.length]}" stroke-width="3" stroke-linecap="round"/>${circles}`;
      }).join("");
      const axis = `
        <line x1="${pad.left}" y1="${height - pad.bottom}" x2="${width - pad.right}" y2="${height - pad.bottom}" stroke="#d8d1bd"/>
        <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${height - pad.bottom}" stroke="#d8d1bd"/>
        <text x="${pad.left}" y="${pad.top + 4}" fill="#5f6f66" font-size="11">${number(maxY)}</text>
        <text x="${pad.left}" y="${height - 12}" fill="#5f6f66" font-size="11">${dates[0] || ""}</text>
        <text x="${width - pad.right}" y="${height - 12}" text-anchor="end" fill="#5f6f66" font-size="11">${dates[dates.length - 1] || ""}</text>
      `;
      const legend = symbols.map((symbol, index) => `<span style="color:${colors[index % colors.length]};font-weight:700">${symbol}</span>`).join(" · ");
      els.trend.innerHTML = `${axis}${paths}<foreignObject x="${pad.left}" y="4" width="${width - pad.left - pad.right}" height="24"><div xmlns="http://www.w3.org/1999/xhtml" style="font:12px Aptos, Segoe UI, sans-serif;color:#5f6f66;text-align:right">${legend}</div></foreignObject>`;
    }

    function renderAll() {
      renderMetrics();
      renderTrend();
      renderTable(els.walls, [
        { key: "symbol", label: "Symbol" },
        { key: "expiration", label: "Expiration" },
        { key: "call_wall", label: "Call Wall", format: number, className: () => "call" },
        { key: "call_wall_oi", label: "Call Wall OI", format: number },
        { key: "put_wall", label: "Put Wall", format: number, className: () => "put" },
        { key: "put_wall_oi", label: "Put Wall OI", format: number },
      ], filtered(data.walls));
      renderTable(els.expirations, [
        { key: "symbol", label: "Symbol" },
        { key: "expiration", label: "Expiration" },
        { key: "call_oi", label: "Call OI", format: number, className: () => "call" },
        { key: "put_oi", label: "Put OI", format: number, className: () => "put" },
        { key: "total_oi", label: "Total OI", format: number },
        { key: "put_call_ratio", label: "PCR", format: (value) => number(value, 2) },
      ], filtered(data.expirationSummary));
      renderTable(els.strikes, [
        { key: "symbol", label: "Symbol" },
        { key: "expiration", label: "Expiration" },
        { key: "strike", label: "Strike", format: number },
        { key: "call_oi", label: "Call OI", format: number, className: () => "call" },
        { key: "put_oi", label: "Put OI", format: number, className: () => "put" },
        { key: "total_oi", label: "Total OI", format: number },
      ], filtered(data.strikes).sort((a, b) => (Number(b.total_oi) || 0) - (Number(a.total_oi) || 0)).slice(0, 250));
      renderTable(els.runs, [
        { key: "started_at", label: "Started" },
        { key: "status", label: "Status" },
        { key: "symbols", label: "Symbols" },
        { key: "message", label: "Message" },
      ], data.runs.slice(0, 8), "No run records");
    }

    fillSelect(els.symbol, data.symbols, "All Symbols");
    fillSelect(els.expiration, data.expirations, "All Expirations");
    els.symbol.addEventListener("change", () => { state.symbol = els.symbol.value; renderAll(); });
    els.expiration.addEventListener("change", () => { state.expiration = els.expiration.value; renderAll(); });
    els.strike.addEventListener("input", () => { state.strike = els.strike.value.trim(); renderAll(); });
    window.addEventListener("resize", renderTrend);
    renderAll();
  </script>
</body>
</html>"""
)


def generate_dashboard(db_path: str = DEFAULT_DB_PATH, output_path: str = DEFAULT_OUTPUT_PATH) -> Path:
    db_file = Path(db_path)
    output_file = Path(output_path)
    payload = build_dashboard_payload(db_file)
    html = HTML_TEMPLATE.replace("__DASHBOARD_PAYLOAD__", json.dumps(payload, ensure_ascii=False))
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(html, encoding="utf-8")
    return output_file


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate an HTML dashboard from daily option OI SQLite history.")
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH, help="SQLite DB generated by daily_oi_tracker.py.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="HTML dashboard output path.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    path = generate_dashboard(db_path=args.db_path, output_path=args.output)
    print(f"OI dashboard saved: {path.resolve()}")
