"""
Daily option open-interest tracker for Interactive Brokers via ib_async.

This tracker extends the one-shot OI snapshot flow by:
1. Fetching OI snapshots for explicitly requested symbols.
2. Upserting contract-level rows into a SQLite history database.
3. Comparing today's rows against the most recent prior snapshot date.
4. Writing a Markdown report focused on day-over-day OI change.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from ib_client import IBClient
from oi_dashboard import generate_dashboard
from option_oi import OptionOIAnalyzer, _df_to_markdown

log = logging.getLogger(__name__)

HISTORY_COLUMNS = [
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
RUN_STATUS_COLUMNS = [
    "started_at",
    "finished_at",
    "symbols",
    "status",
    "message",
    "report_path",
]
UNIQUE_KEY = ["snapshot_date", "symbol", "expiration", "strike", "right"]
DEFAULT_SYMBOLS_FILE = "tracked_symbols.txt"


def _normalize_symbols(symbols: list[str]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for symbol in symbols:
        value = str(symbol or "").strip().upper()
        if not value or value in seen:
            continue
        normalized.append(value)
        seen.add(value)
    return normalized


def _load_symbols_from_file(path: Path) -> list[str]:
    if not path.exists():
        return []

    symbols = []
    for line in path.read_text(encoding="utf-8").splitlines():
        value = line.strip()
        if not value or value.startswith("#"):
            continue
        symbols.append(value)
    return _normalize_symbols(symbols)


def _resolve_symbols(symbols: list[str], symbols_file: str | None, output_dir: str) -> list[str]:
    direct = _normalize_symbols(symbols)
    if direct:
        return direct

    if not symbols_file:
        return []

    file_path = Path(symbols_file)
    if not file_path.is_absolute():
        file_path = Path(output_dir) / file_path
    return _load_symbols_from_file(file_path)


def _empty_history() -> pd.DataFrame:
    return pd.DataFrame(columns=HISTORY_COLUMNS)


def _connect_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS oi_snapshots (
            snapshot_date TEXT NOT NULL,
            snapshot_timestamp TEXT NOT NULL,
            symbol TEXT NOT NULL,
            expiration TEXT NOT NULL,
            strike REAL NOT NULL,
            right TEXT NOT NULL,
            open_interest REAL,
            option_volume REAL,
            implied_vol REAL,
            bid REAL,
            ask REAL,
            last REAL,
            underlying_price REAL,
            PRIMARY KEY (snapshot_date, symbol, expiration, strike, right)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS tracker_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at TEXT NOT NULL,
            finished_at TEXT,
            symbols TEXT NOT NULL,
            status TEXT NOT NULL,
            message TEXT,
            report_path TEXT
        )
        """
    )
    conn.commit()
    return conn


def _load_history_from_db(conn: sqlite3.Connection) -> pd.DataFrame:
    query = """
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
    """
    history = pd.read_sql_query(query, conn)
    if history.empty:
        return _empty_history()

    history["snapshot_date"] = history["snapshot_date"].astype("string")
    history["snapshot_timestamp"] = history["snapshot_timestamp"].astype("string")
    history["symbol"] = history["symbol"].astype("string")
    history["expiration"] = history["expiration"].astype("string")
    history["right"] = history["right"].astype("string")

    numeric_columns = [
        "strike",
        "open_interest",
        "option_volume",
        "implied_vol",
        "bid",
        "ask",
        "last",
        "underlying_price",
    ]
    for column in numeric_columns:
        history[column] = pd.to_numeric(history[column], errors="coerce")
    return history[HISTORY_COLUMNS].copy()


def _prepare_snapshot(raw: pd.DataFrame, snapshot_at: datetime) -> pd.DataFrame:
    if raw.empty:
        return _empty_history()

    snapshot = raw.copy()
    snapshot.insert(0, "snapshot_timestamp", snapshot_at.strftime("%Y-%m-%d %H:%M:%S"))
    snapshot.insert(0, "snapshot_date", snapshot_at.strftime("%Y-%m-%d"))

    for column in HISTORY_COLUMNS:
        if column not in snapshot.columns:
            snapshot[column] = pd.NA
    return snapshot[HISTORY_COLUMNS].copy()


def _save_snapshot_to_db(conn: sqlite3.Connection, snapshot: pd.DataFrame) -> None:
    if snapshot.empty:
        return

    rows = [
        tuple(None if pd.isna(value) else value for value in row)
        for row in snapshot.itertuples(index=False, name=None)
    ]
    conn.executemany(
        """
        INSERT INTO oi_snapshots (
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
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(snapshot_date, symbol, expiration, strike, right) DO UPDATE SET
            snapshot_timestamp = excluded.snapshot_timestamp,
            open_interest = excluded.open_interest,
            option_volume = excluded.option_volume,
            implied_vol = excluded.implied_vol,
            bid = excluded.bid,
            ask = excluded.ask,
            last = excluded.last,
            underlying_price = excluded.underlying_price
        """,
        rows,
    )
    conn.commit()


def _save_history_csv(history: pd.DataFrame, path: Path | None) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(path, index=False, encoding="utf-8")


def _start_run(
    conn: sqlite3.Connection,
    *,
    started_at: datetime,
    symbols: list[str],
) -> int:
    cursor = conn.execute(
        """
        INSERT INTO tracker_runs (started_at, symbols, status)
        VALUES (?, ?, ?)
        """,
        (
            started_at.strftime("%Y-%m-%d %H:%M:%S"),
            ",".join(symbols),
            "RUNNING",
        ),
    )
    conn.commit()
    return int(cursor.lastrowid)


def _finish_run(
    conn: sqlite3.Connection,
    run_id: int,
    *,
    finished_at: datetime,
    status: str,
    message: str,
    report_path: Path | None,
) -> None:
    conn.execute(
        """
        UPDATE tracker_runs
        SET finished_at = ?, status = ?, message = ?, report_path = ?
        WHERE id = ?
        """,
        (
            finished_at.strftime("%Y-%m-%d %H:%M:%S"),
            status,
            message,
            str(report_path.resolve()) if report_path else None,
            run_id,
        ),
    )
    conn.commit()


def _build_today_comparison(history: pd.DataFrame, snapshot_date: str) -> pd.DataFrame:
    if history.empty:
        return history.copy()

    ordered = history.copy()
    ordered["_snapshot_date_dt"] = pd.to_datetime(ordered["snapshot_date"], errors="coerce")
    ordered["_snapshot_ts_dt"] = pd.to_datetime(ordered["snapshot_timestamp"], errors="coerce")
    ordered = ordered.sort_values(
        ["symbol", "expiration", "strike", "right", "_snapshot_date_dt", "_snapshot_ts_dt"],
        kind="stable",
    )

    contract_key = ["symbol", "expiration", "strike", "right"]
    ordered["previous_snapshot_date"] = ordered.groupby(contract_key)["snapshot_date"].shift(1)
    ordered["previous_open_interest"] = ordered.groupby(contract_key)["open_interest"].shift(1)
    ordered["oi_change"] = ordered["open_interest"] - ordered["previous_open_interest"]

    today = ordered[ordered["snapshot_date"] == snapshot_date].copy()
    today["change_status"] = "CHANGED"
    today.loc[today["previous_snapshot_date"].isna(), "change_status"] = "NEW"
    today.loc[today["open_interest"].isna(), "change_status"] = "NO_CURRENT_OI"
    today.loc[
        today["previous_snapshot_date"].notna() & today["oi_change"].isna(),
        "change_status",
    ] = "MISSING_COMPARISON"

    return today.drop(columns=["_snapshot_date_dt", "_snapshot_ts_dt"]).reset_index(drop=True)


def _symbol_summary(today: pd.DataFrame) -> pd.DataFrame:
    if today.empty:
        return pd.DataFrame()

    summary = (
        today.groupby("symbol", as_index=False)
        .agg(
            contracts=("right", "count"),
            total_oi=("open_interest", "sum"),
            previous_total_oi=("previous_open_interest", "sum"),
            total_oi_change=("oi_change", "sum"),
            avg_underlying_price=("underlying_price", "mean"),
        )
        .sort_values("symbol")
        .reset_index(drop=True)
    )
    summary["new_contracts"] = (
        today.groupby("symbol")["change_status"]
        .apply(lambda series: int((series == "NEW").sum()))
        .reindex(summary["symbol"])
        .to_list()
    )
    return summary


def _expiration_summary(today: pd.DataFrame) -> pd.DataFrame:
    if today.empty:
        return pd.DataFrame()

    current = (
        today.groupby(["symbol", "expiration", "right"], as_index=False)["open_interest"]
        .sum()
        .pivot_table(
            index=["symbol", "expiration"],
            columns="right",
            values="open_interest",
            aggfunc="sum",
        )
        .rename(columns={"C": "call_oi", "P": "put_oi"})
        .reset_index()
    )
    previous = (
        today.groupby(["symbol", "expiration", "right"], as_index=False)["previous_open_interest"]
        .sum()
        .pivot_table(
            index=["symbol", "expiration"],
            columns="right",
            values="previous_open_interest",
            aggfunc="sum",
        )
        .rename(columns={"C": "prev_call_oi", "P": "prev_put_oi"})
        .reset_index()
    )

    summary = current.merge(previous, on=["symbol", "expiration"], how="outer")
    for column in ["call_oi", "put_oi", "prev_call_oi", "prev_put_oi"]:
        if column not in summary.columns:
            summary[column] = 0.0
        summary[column] = summary[column].fillna(0.0)

    summary["total_oi"] = summary["call_oi"] + summary["put_oi"]
    summary["previous_total_oi"] = summary["prev_call_oi"] + summary["prev_put_oi"]
    summary["call_oi_change"] = summary["call_oi"] - summary["prev_call_oi"]
    summary["put_oi_change"] = summary["put_oi"] - summary["prev_put_oi"]
    summary["total_oi_change"] = summary["total_oi"] - summary["previous_total_oi"]
    return summary.sort_values(["symbol", "expiration"]).reset_index(drop=True)


def _strike_change_summary(today: pd.DataFrame) -> pd.DataFrame:
    if today.empty:
        return pd.DataFrame()

    current = (
        today.groupby(["symbol", "expiration", "strike", "right"], as_index=False)["open_interest"]
        .sum()
        .pivot_table(
            index=["symbol", "expiration", "strike"],
            columns="right",
            values="open_interest",
            aggfunc="sum",
        )
        .rename(columns={"C": "call_oi", "P": "put_oi"})
        .reset_index()
    )
    previous = (
        today.groupby(["symbol", "expiration", "strike", "right"], as_index=False)["previous_open_interest"]
        .sum()
        .pivot_table(
            index=["symbol", "expiration", "strike"],
            columns="right",
            values="previous_open_interest",
            aggfunc="sum",
        )
        .rename(columns={"C": "prev_call_oi", "P": "prev_put_oi"})
        .reset_index()
    )
    status = (
        today.groupby(["symbol", "expiration", "strike"], as_index=False)
        .agg(
            current_legs=("open_interest", "count"),
            new_legs=("change_status", lambda series: int((series == "NEW").sum())),
        )
    )

    summary = current.merge(previous, on=["symbol", "expiration", "strike"], how="outer")
    summary = summary.merge(status, on=["symbol", "expiration", "strike"], how="left")
    for column in ["call_oi", "put_oi", "prev_call_oi", "prev_put_oi"]:
        if column not in summary.columns:
            summary[column] = 0.0
        summary[column] = summary[column].fillna(0.0)

    summary["current_legs"] = summary["current_legs"].fillna(0).astype(int)
    summary["new_legs"] = summary["new_legs"].fillna(0).astype(int)
    summary["total_oi"] = summary["call_oi"] + summary["put_oi"]
    summary["previous_total_oi"] = summary["prev_call_oi"] + summary["prev_put_oi"]
    summary["call_oi_change"] = summary["call_oi"] - summary["prev_call_oi"]
    summary["put_oi_change"] = summary["put_oi"] - summary["prev_put_oi"]
    summary["total_oi_change"] = summary["total_oi"] - summary["previous_total_oi"]
    return summary.sort_values(
        ["symbol", "total_oi_change", "expiration", "strike"],
        ascending=[True, False, True, True],
        kind="stable",
    ).reset_index(drop=True)


def _new_contracts_summary(today: pd.DataFrame) -> pd.DataFrame:
    if today.empty:
        return pd.DataFrame()

    new_rows = today[today["change_status"] == "NEW"].copy()
    if new_rows.empty:
        return pd.DataFrame()

    return new_rows[
        [
            "symbol",
            "expiration",
            "strike",
            "right",
            "open_interest",
            "option_volume",
            "underlying_price",
        ]
    ].sort_values(["symbol", "expiration", "strike", "right"]).reset_index(drop=True)


def _build_markdown_report(
    *,
    snapshot_at: datetime,
    db_path: Path,
    symbols: list[str],
    today: pd.DataFrame,
    skipped: list[dict[str, str]],
    top_n: int,
) -> str:
    symbol_summary = _symbol_summary(today)
    expiration_summary = _expiration_summary(today)
    strike_summary = _strike_change_summary(today)
    new_contracts = _new_contracts_summary(today)

    lines = [
        "# Daily Option OI Change Report",
        "",
        f"> Generated: {snapshot_at.strftime('%Y-%m-%d %H:%M:%S')}",
        f"> Symbols: {', '.join(symbols)}",
        f"> SQLite DB: {db_path.resolve()}",
        "",
        "## Symbol Summary",
        "",
        _df_to_markdown(symbol_summary, decimals=2),
        "",
        "## Expiration Summary",
        "",
        _df_to_markdown(expiration_summary, decimals=2),
        "",
    ]

    if not new_contracts.empty:
        lines.extend(
            [
                "## New Contracts",
                "",
                _df_to_markdown(new_contracts, decimals=2, max_rows=top_n * max(len(symbols), 1)),
                "",
            ]
        )

    for symbol in symbols:
        symbol_strikes = strike_summary[strike_summary["symbol"] == symbol].copy()
        if symbol_strikes.empty:
            continue

        largest_increase = symbol_strikes.sort_values(
            ["total_oi_change", "strike"],
            ascending=[False, True],
            kind="stable",
        ).head(1)
        largest_decrease = symbol_strikes.sort_values(
            ["total_oi_change", "strike"],
            ascending=[True, True],
            kind="stable",
        ).head(1)
        top_increase = symbol_strikes.sort_values(
            ["total_oi_change", "strike"],
            ascending=[False, True],
            kind="stable",
        ).head(top_n)
        top_decrease = symbol_strikes.sort_values(
            ["total_oi_change", "strike"],
            ascending=[True, True],
            kind="stable",
        ).head(top_n)

        lines.extend(
            [
                f"## {symbol}",
                "",
                "Largest total OI increase:",
                "",
                _df_to_markdown(largest_increase, decimals=2),
                "",
                "Largest total OI decrease:",
                "",
                _df_to_markdown(largest_decrease, decimals=2),
                "",
                f"Top {top_n} OI increases:",
                "",
                _df_to_markdown(top_increase, decimals=2),
                "",
                f"Top {top_n} OI decreases:",
                "",
                _df_to_markdown(top_decrease, decimals=2),
                "",
            ]
        )

    if skipped:
        lines.extend(
            [
                "## Skipped Symbols",
                "",
                _df_to_markdown(pd.DataFrame(skipped), decimals=2),
                "",
            ]
        )

    return "\n".join(lines)


async def generate_daily_oi_change_report(
    *,
    symbols: list[str] | None = None,
    symbols_file: str | None = DEFAULT_SYMBOLS_FILE,
    host: str = "127.0.0.1",
    port: int = 7497,
    client_id: int = 8,
    output_dir: str = ".",
    db_path: str = "daily_option_oi.sqlite",
    history_csv: str | None = "daily_option_oi_history.csv",
    dashboard_output: str | None = "oi_dashboard.html",
    max_expirations: int = 2,
    strikes_each_side: int = 10,
    snapshot_wait: float = 4.0,
    top_n: int = 10,
) -> Path | None:
    output_path = Path(output_dir)
    symbols = _resolve_symbols(symbols or [], symbols_file, output_dir)
    if not symbols:
        raise ValueError("At least one symbol is required, either directly or via symbols file.")

    db_file = Path(db_path)
    if not db_file.is_absolute():
        db_file = output_path / db_file

    history_file = None
    if history_csv:
        history_file = Path(history_csv)
        if not history_file.is_absolute():
            history_file = output_path / history_file

    dashboard_file = None
    if dashboard_output:
        dashboard_file = Path(dashboard_output)
        if not dashboard_file.is_absolute():
            dashboard_file = output_path / dashboard_file

    conn = _connect_db(db_file)
    snapshot_at = datetime.now()
    run_id = _start_run(conn, started_at=snapshot_at, symbols=symbols)

    client = IBClient(host=host, port=port, client_id=client_id)
    connected = await client.connect()
    if not connected:
        _finish_run(
            conn,
            run_id,
            finished_at=datetime.now(),
            status="FAILED",
            message="Failed to connect to TWS / IB Gateway.",
            report_path=None,
        )
        conn.close()
        log.error("Failed to connect to TWS / IB Gateway.")
        return None

    try:
        analyzer = OptionOIAnalyzer(client.ib)
        raw_frames: list[pd.DataFrame] = []
        skipped: list[dict[str, str]] = []

        for symbol in symbols:
            log.info("Fetching daily option OI snapshot for %s", symbol)
            try:
                raw = await analyzer.fetch_stock_option_oi(
                    symbol=symbol,
                    max_expirations=max_expirations,
                    strikes_each_side=strikes_each_side,
                    snapshot_wait=snapshot_wait,
                )
            except Exception as exc:
                log.exception("Failed to fetch OI for %s: %s", symbol, exc)
                skipped.append({"symbol": symbol, "reason": str(exc)})
                continue

            if raw.empty:
                skipped.append({"symbol": symbol, "reason": "No option OI rows returned"})
                continue

            raw_frames.append(_prepare_snapshot(raw, snapshot_at))
            await asyncio.sleep(1)

        if not raw_frames:
            _finish_run(
                conn,
                run_id,
                finished_at=datetime.now(),
                status="NO_DATA",
                message="No option OI snapshots were collected.",
                report_path=None,
            )
            log.warning("No option OI snapshots were collected.")
            return None

        snapshot = pd.concat(raw_frames, ignore_index=True)
        _save_snapshot_to_db(conn, snapshot)

        history = _load_history_from_db(conn)
        _save_history_csv(history, history_file)

        today = _build_today_comparison(
            history,
            snapshot_date=snapshot_at.strftime("%Y-%m-%d"),
        )

        markdown = _build_markdown_report(
            snapshot_at=snapshot_at,
            db_path=db_file,
            symbols=symbols,
            today=today,
            skipped=skipped,
            top_n=top_n,
        )
        report_path = output_path / f"daily_option_oi_change_{snapshot_at.strftime('%Y%m%d_%H%M')}.md"
        output_path.mkdir(parents=True, exist_ok=True)
        report_path.write_text(markdown, encoding="utf-8")

        _finish_run(
            conn,
            run_id,
            finished_at=datetime.now(),
            status="OK",
            message=f"Tracked {len(symbols)} symbols.",
            report_path=report_path,
        )

        print(f"Daily option OI change report saved: {report_path.resolve()}")
        print(f"OI history SQLite saved: {db_file.resolve()}")
        if history_file is not None:
            print(f"OI history CSV snapshot saved: {history_file.resolve()}")
        if dashboard_file is not None:
            generate_dashboard(db_path=str(db_file), output_path=str(dashboard_file))
            print(f"OI dashboard saved: {dashboard_file.resolve()}")
        return report_path
    finally:
        client.disconnect()
        conn.close()


def _parse_args():
    parser = argparse.ArgumentParser(description="Track daily option OI changes for explicit symbols.")
    parser.add_argument("symbols", nargs="*", help="Symbols to track, for example: NVDA AAPL TSLA")
    parser.add_argument("--symbols-file", default=DEFAULT_SYMBOLS_FILE, help="Optional tracked-symbols file used when no symbols are passed.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7497)
    parser.add_argument("--client-id", type=int, default=8)
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--db-path", default="daily_option_oi.sqlite")
    parser.add_argument("--history-csv", default="daily_option_oi_history.csv")
    parser.add_argument("--dashboard-output", default="oi_dashboard.html", help="HTML dashboard output path. Use an empty string to skip.")
    parser.add_argument("--expirations", type=int, default=2)
    parser.add_argument("--strikes", type=int, default=10, help="Strikes each side around current price.")
    parser.add_argument("--snapshot-wait", type=float, default=4.0)
    parser.add_argument("--top-n", type=int, default=10, help="Rows to show in top increase/decrease tables.")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = _parse_args()
    asyncio.run(
        generate_daily_oi_change_report(
            symbols=args.symbols,
            symbols_file=args.symbols_file,
            host=args.host,
            port=args.port,
            client_id=args.client_id,
            output_dir=args.output_dir,
            db_path=args.db_path,
            history_csv=args.history_csv,
            dashboard_output=args.dashboard_output or None,
            max_expirations=args.expirations,
            strikes_each_side=args.strikes,
            snapshot_wait=args.snapshot_wait,
            top_n=args.top_n,
        )
    )
