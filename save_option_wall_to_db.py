"""
Save option wall/OI report CSVs into SQLite and generate a short summary.
"""

from __future__ import annotations

import argparse
import glob
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from option_oi import OptionOIAnalyzer, _df_to_markdown


DEFAULT_DB_PATH = "option_wall_oi.sqlite"


def _latest(pattern: str) -> Path:
    matches = [Path(path) for path in glob.glob(pattern)]
    if not matches:
        raise FileNotFoundError(f"No files matched: {pattern}")
    return max(matches, key=lambda path: path.stat().st_mtime)


def _load_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "expiration" in frame.columns:
        frame["expiration"] = frame["expiration"].astype(str)
    return frame


def _write_table(conn: sqlite3.Connection, table: str, frame: pd.DataFrame, scan_id: str) -> None:
    data = frame.copy()
    data.insert(0, "scan_id", scan_id)
    existing_columns = {
        row[1]
        for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
    }
    for column in data.columns:
        if column in existing_columns:
            continue
        sql_type = "REAL" if pd.api.types.is_numeric_dtype(data[column]) else "TEXT"
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}")
    conn.commit()
    conn.execute(f"DELETE FROM {table} WHERE scan_id = ?", (scan_id,))
    data.to_sql(table, conn, if_exists="append", index=False)


def _ensure_tables(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS option_wall_scans (
            scan_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            raw_csv TEXT,
            strike_csv TEXT,
            wall_csv TEXT,
            expiration_csv TEXT,
            report_md TEXT,
            summary_md TEXT,
            pie_html TEXT,
            symbols TEXT,
            latest_expiration TEXT
        )
        """
    )
    for table in [
        "option_wall_raw",
        "option_wall_strikes",
        "option_wall_walls",
        "option_wall_expirations",
    ]:
        conn.execute(f"CREATE TABLE IF NOT EXISTS {table} (scan_id TEXT)")
    conn.commit()


def _symbol_coverage(raw: pd.DataFrame) -> pd.DataFrame:
    return (
        raw.groupby("symbol")
        .agg(
            expirations=("expiration", "nunique"),
            rows=("symbol", "size"),
            total_oi=("open_interest", "sum"),
            underlying_price=("underlying_price", "max"),
        )
        .reset_index()
        .sort_values("total_oi", ascending=False)
    )


def _top_expirations(expirations: pd.DataFrame) -> pd.DataFrame:
    return expirations.sort_values(["symbol", "total_oi"], ascending=[True, False]).groupby("symbol").head(3)


def _build_summary(
    *,
    scan_id: str,
    raw: pd.DataFrame,
    walls: pd.DataFrame,
    expirations: pd.DataFrame,
    strike_summary: pd.DataFrame,
    db_path: Path,
) -> str:
    coverage = _symbol_coverage(raw)
    analyzer = OptionOIAnalyzer(None)
    aggregate_walls = analyzer.aggregate_wall_summary(strike_summary)
    top_exp = _top_expirations(expirations)
    top_strikes = (
        strike_summary.sort_values(["symbol", "total_oi"], ascending=[True, False])
        .groupby("symbol")
        .head(5)
    )

    return "\n".join(
        [
            "# Option Wall/OI Short Summary",
            "",
            f"> Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"> Scan ID: {scan_id}",
            f"> SQLite DB: {db_path.resolve()}",
            "",
            "## Coverage",
            "",
            _df_to_markdown(coverage, decimals=2),
            "",
            "## Aggregate Walls",
            "",
            _df_to_markdown(aggregate_walls, decimals=2),
            "",
            "## Top Expirations By Symbol",
            "",
            _df_to_markdown(top_exp, decimals=2),
            "",
            "## Top Strikes By Symbol",
            "",
            _df_to_markdown(top_strikes, decimals=2),
            "",
            "## Notes",
            "",
            "- AMZN returned 0 OI in this scan, so treat its wall data as incomplete.",
            "- The scan used the near-price strike window from the report, not every strike in each option chain.",
            "",
        ]
    )


def _build_pie_html(scan_id: str, coverage: pd.DataFrame) -> str:
    rows = coverage[coverage["total_oi"].fillna(0) > 0].copy()
    colors = ["#245d85", "#b78319", "#1f7a4d", "#bb433d", "#6b5fa3", "#7a6a4c", "#2f6f73"]
    total = float(rows["total_oi"].sum()) if not rows.empty else 0.0
    start = 0.0
    stops = []
    legend = []
    for index, row in rows.reset_index(drop=True).iterrows():
        value = float(row["total_oi"] or 0)
        pct = value / total * 100 if total else 0
        end = start + pct
        color = colors[index % len(colors)]
        stops.append(f"{color} {start:.4f}% {end:.4f}%")
        legend.append(
            {
                "symbol": row["symbol"],
                "total_oi": value,
                "pct": pct,
                "color": color,
            }
        )
        start = end
    gradient = ", ".join(stops) if stops else "#d8d1bd 0% 100%"
    legend_json = json.dumps(legend, ensure_ascii=False)
    return f"""<!doctype html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Option OI Share Pie</title>
  <style>
    body {{ margin: 0; padding: 32px; font-family: Segoe UI, Noto Sans TC, sans-serif; background: #f6f3ea; color: #17201b; }}
    h1 {{ margin: 0 0 6px; font-size: 34px; letter-spacing: 0; }}
    .sub {{ color: #5f6f66; margin-bottom: 26px; }}
    .wrap {{ display: grid; grid-template-columns: minmax(260px, 420px) minmax(280px, 1fr); gap: 32px; align-items: center; }}
    .pie {{ width: min(72vw, 420px); aspect-ratio: 1; border-radius: 50%; background: conic-gradient({gradient}); box-shadow: 0 18px 46px rgba(23,32,27,.16); }}
    table {{ width: 100%; border-collapse: collapse; background: #fffdf7; border: 1px solid #d8d1bd; border-radius: 8px; overflow: hidden; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #e4decb; text-align: right; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ color: #5f6f66; font-size: 12px; text-transform: uppercase; }}
    .swatch {{ display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 8px; vertical-align: -1px; }}
    @media (max-width: 760px) {{ .wrap {{ grid-template-columns: 1fr; }} body {{ padding: 20px; }} }}
  </style>
</head>
<body>
  <h1>Option OI Share</h1>
  <div class="sub">Scan ID: {scan_id}</div>
  <main class="wrap">
    <div class="pie" aria-label="Total OI pie chart"></div>
    <table>
      <thead><tr><th>Symbol</th><th>Total OI</th><th>Share</th></tr></thead>
      <tbody id="rows"></tbody>
    </table>
  </main>
  <script>
    const data = {legend_json};
    const fmt = new Intl.NumberFormat("en-US", {{ maximumFractionDigits: 0 }});
    const pct = new Intl.NumberFormat("en-US", {{ maximumFractionDigits: 2 }});
    document.getElementById("rows").innerHTML = data.map(row =>
      `<tr><td><span class="swatch" style="background:${{row.color}}"></span>${{row.symbol}}</td><td>${{fmt.format(row.total_oi)}}</td><td>${{pct.format(row.pct)}}%</td></tr>`
    ).join("");
  </script>
</body>
</html>"""


def save_latest_option_wall_report(
    *,
    db_path: str = DEFAULT_DB_PATH,
    raw_csv: str | None = None,
    strike_csv: str | None = None,
    wall_csv: str | None = None,
    expiration_csv: str | None = None,
    report_md: str | None = None,
    output_dir: str = ".",
) -> tuple[Path, Path, Path]:
    raw_path = Path(raw_csv) if raw_csv else _latest("option_wall_oi_raw_*.csv")
    strike_path = Path(strike_csv) if strike_csv else _latest("option_wall_oi_strikes_*.csv")
    wall_path = Path(wall_csv) if wall_csv else _latest("option_wall_oi_walls_*.csv")
    expiration_path = Path(expiration_csv) if expiration_csv else _latest("option_wall_oi_expirations_*.csv")
    report_path = Path(report_md) if report_md else _latest("option_wall_oi_*.md")

    raw = _load_csv(raw_path)
    strikes = _load_csv(strike_path)
    walls = _load_csv(wall_path)
    expirations = _load_csv(expiration_path)

    scan_id = f"wall_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    db_file = Path(db_path)
    summary_path = Path(output_dir) / f"option_wall_oi_summary_{scan_id}.md"
    pie_path = Path(output_dir) / f"option_wall_oi_pie_{scan_id}.html"

    summary = _build_summary(
        scan_id=scan_id,
        raw=raw,
        walls=walls,
        expirations=expirations,
        strike_summary=strikes,
        db_path=db_file,
    )
    summary_path.write_text(summary, encoding="utf-8")
    pie_path.write_text(_build_pie_html(scan_id, _symbol_coverage(raw)), encoding="utf-8")

    with sqlite3.connect(db_file) as conn:
        _ensure_tables(conn)
        _write_table(conn, "option_wall_raw", raw, scan_id)
        _write_table(conn, "option_wall_strikes", strikes, scan_id)
        _write_table(conn, "option_wall_walls", walls, scan_id)
        _write_table(conn, "option_wall_expirations", expirations, scan_id)
        conn.execute(
            """
            INSERT OR REPLACE INTO option_wall_scans (
                scan_id,
                created_at,
                raw_csv,
                strike_csv,
                wall_csv,
                expiration_csv,
                report_md,
                summary_md,
                pie_html,
                symbols,
                latest_expiration
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                scan_id,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                str(raw_path.resolve()),
                str(strike_path.resolve()),
                str(wall_path.resolve()),
                str(expiration_path.resolve()),
                str(report_path.resolve()),
                str(summary_path.resolve()),
                str(pie_path.resolve()),
                ",".join(sorted(raw["symbol"].dropna().astype(str).unique())),
                str(raw["expiration"].dropna().max()),
            ),
        )
        conn.commit()

    print(f"SQLite saved: {db_file.resolve()}")
    print(f"Summary saved: {summary_path.resolve()}")
    print(f"Pie chart saved: {pie_path.resolve()}")
    return db_file, summary_path, pie_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Save latest option wall/OI CSV outputs to SQLite.")
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--raw-csv")
    parser.add_argument("--strike-csv")
    parser.add_argument("--wall-csv")
    parser.add_argument("--expiration-csv")
    parser.add_argument("--report-md")
    parser.add_argument("--output-dir", default=".")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    save_latest_option_wall_report(
        db_path=args.db_path,
        raw_csv=args.raw_csv,
        strike_csv=args.strike_csv,
        wall_csv=args.wall_csv,
        expiration_csv=args.expiration_csv,
        report_md=args.report_md,
        output_dir=args.output_dir,
    )
