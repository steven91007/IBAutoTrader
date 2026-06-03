"""
Daily option open-interest tracker for Interactive Brokers via ib_async.

This tracker extends the one-shot OI snapshot flow by:
1. Fetching OI snapshots for explicitly requested symbols.
2. Appending/upserting daily contract-level rows into a CSV history file.
3. Comparing today's rows against the most recent prior snapshot date.
4. Writing a Markdown report focused on day-over-day OI change.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

from ib_client import IBClient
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
UNIQUE_KEY = ["snapshot_date", "symbol", "expiration", "strike", "right"]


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


def _empty_history() -> pd.DataFrame:
    return pd.DataFrame(columns=HISTORY_COLUMNS)


def _load_history(path: Path) -> pd.DataFrame:
    if not path.exists():
        return _empty_history()

    history = pd.read_csv(path)
    for column in HISTORY_COLUMNS:
        if column not in history.columns:
            history[column] = pd.NA
    history = history[HISTORY_COLUMNS].copy()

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
    return history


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


def _merge_history(history: pd.DataFrame, snapshot: pd.DataFrame) -> pd.DataFrame:
    combined = pd.concat([history, snapshot], ignore_index=True)
    if combined.empty:
        return _empty_history()

    combined["_sort_ts"] = pd.to_datetime(combined["snapshot_timestamp"], errors="coerce")
    combined = combined.sort_values(
        UNIQUE_KEY + ["_sort_ts"],
        kind="stable",
    )
    combined = combined.drop_duplicates(subset=UNIQUE_KEY, keep="last")
    combined = combined.drop(columns="_sort_ts")
    combined = combined.sort_values(
        ["snapshot_date", "symbol", "expiration", "strike", "right"],
        kind="stable",
    ).reset_index(drop=True)
    return combined


def _save_history(history: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(path, index=False, encoding="utf-8")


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
    history_path: Path,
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
        f"> History CSV: {history_path.resolve()}",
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
    symbols: list[str],
    host: str = "127.0.0.1",
    port: int = 7497,
    client_id: int = 8,
    output_dir: str = ".",
    history_csv: str = "daily_option_oi_history.csv",
    max_expirations: int = 2,
    strikes_each_side: int = 10,
    snapshot_wait: float = 4.0,
    top_n: int = 10,
) -> Path | None:
    symbols = _normalize_symbols(symbols)
    if not symbols:
        raise ValueError("At least one symbol is required.")

    client = IBClient(host=host, port=port, client_id=client_id)
    connected = await client.connect()
    if not connected:
        log.error("Failed to connect to TWS / IB Gateway.")
        return None

    snapshot_at = datetime.now()
    output_path = Path(output_dir)
    history_path = Path(history_csv)
    if not history_path.is_absolute():
        history_path = output_path / history_path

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
            log.warning("No option OI snapshots were collected.")
            return None

        snapshot = pd.concat(raw_frames, ignore_index=True)
        history = _load_history(history_path)
        merged_history = _merge_history(history, snapshot)
        _save_history(merged_history, history_path)

        today = _build_today_comparison(
            merged_history,
            snapshot_date=snapshot_at.strftime("%Y-%m-%d"),
        )

        markdown = _build_markdown_report(
            snapshot_at=snapshot_at,
            history_path=history_path,
            symbols=symbols,
            today=today,
            skipped=skipped,
            top_n=top_n,
        )
        report_path = output_path / f"daily_option_oi_change_{snapshot_at.strftime('%Y%m%d_%H%M')}.md"
        output_path.mkdir(parents=True, exist_ok=True)
        report_path.write_text(markdown, encoding="utf-8")
        print(f"Daily option OI change report saved: {report_path.resolve()}")
        print(f"OI history CSV saved: {history_path.resolve()}")
        return report_path
    finally:
        client.disconnect()


def _parse_args():
    parser = argparse.ArgumentParser(description="Track daily option OI changes for explicit symbols.")
    parser.add_argument("symbols", nargs="+", help="Symbols to track, for example: NVDA AAPL TSLA")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7497)
    parser.add_argument("--client-id", type=int, default=8)
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--history-csv", default="daily_option_oi_history.csv")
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
            host=args.host,
            port=args.port,
            client_id=args.client_id,
            output_dir=args.output_dir,
            history_csv=args.history_csv,
            max_expirations=args.expirations,
            strikes_each_side=args.strikes,
            snapshot_wait=args.snapshot_wait,
            top_n=args.top_n,
        )
    )
