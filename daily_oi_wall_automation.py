"""
Daily automation entry point for OI changes plus call/put wall tracking.
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from daily_oi_tracker import DEFAULT_SYMBOLS_FILE, _load_symbols_from_file, generate_daily_oi_change_report
from option_wall_until_report import generate_option_wall_until_report
from save_option_wall_to_db import save_latest_option_wall_report


def _resolve_symbols(symbols: list[str], symbols_file: str) -> list[str]:
    direct = [symbol.strip().upper() for symbol in symbols if symbol.strip()]
    if direct:
        return list(dict.fromkeys(direct))
    return _load_symbols_from_file(Path(symbols_file))


async def run_daily_oi_wall_automation(
    *,
    symbols: list[str] | None = None,
    symbols_file: str = DEFAULT_SYMBOLS_FILE,
    output_dir: str = ".",
    cutoff: str = "20260930",
    host: str = "127.0.0.1",
    port: int = 7497,
    daily_client_id: int = 8,
    wall_client_id: int = 181,
    daily_expirations: int = 2,
    daily_strikes: int = 10,
    wall_strikes: int = 25,
    daily_snapshot_wait: float = 4.0,
    wall_snapshot_wait: float = 5.0,
) -> None:
    tracked_symbols = _resolve_symbols(symbols or [], symbols_file)
    if not tracked_symbols:
        raise ValueError("No symbols to track.")

    print("=== Daily OI change tracker ===", flush=True)
    await generate_daily_oi_change_report(
        symbols=tracked_symbols,
        symbols_file=None,
        host=host,
        port=port,
        client_id=daily_client_id,
        output_dir=output_dir,
        db_path="daily_option_oi.sqlite",
        history_csv="daily_option_oi_history.csv",
        dashboard_output="oi_dashboard.html",
        max_expirations=daily_expirations,
        strikes_each_side=daily_strikes,
        snapshot_wait=daily_snapshot_wait,
        top_n=10,
    )

    print("=== Call/Put wall tracker ===", flush=True)
    await generate_option_wall_until_report(
        symbols=tracked_symbols,
        cutoff=cutoff,
        host=host,
        port=port,
        client_id=wall_client_id,
        output_dir=output_dir,
        strikes_each_side=wall_strikes,
        snapshot_wait=wall_snapshot_wait,
        pause_between_expirations=0.8,
    )

    print("=== Save wall tracker outputs to SQLite ===", flush=True)
    save_latest_option_wall_report(
        db_path="option_wall_oi.sqlite",
        output_dir=output_dir,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run daily OI changes and call/put wall tracking.")
    parser.add_argument("symbols", nargs="*", help="Optional symbols. Defaults to tracked_symbols.txt.")
    parser.add_argument("--symbols-file", default=DEFAULT_SYMBOLS_FILE)
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--cutoff", default="20260930")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7497)
    parser.add_argument("--daily-client-id", type=int, default=8)
    parser.add_argument("--wall-client-id", type=int, default=181)
    parser.add_argument("--daily-expirations", type=int, default=2)
    parser.add_argument("--daily-strikes", type=int, default=10)
    parser.add_argument("--wall-strikes", type=int, default=25)
    parser.add_argument("--daily-snapshot-wait", type=float, default=4.0)
    parser.add_argument("--wall-snapshot-wait", type=float, default=5.0)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    asyncio.run(
        run_daily_oi_wall_automation(
            symbols=args.symbols,
            symbols_file=args.symbols_file,
            output_dir=args.output_dir,
            cutoff=args.cutoff,
            host=args.host,
            port=args.port,
            daily_client_id=args.daily_client_id,
            wall_client_id=args.wall_client_id,
            daily_expirations=args.daily_expirations,
            daily_strikes=args.daily_strikes,
            wall_strikes=args.wall_strikes,
            daily_snapshot_wait=args.daily_snapshot_wait,
            wall_snapshot_wait=args.wall_snapshot_wait,
        )
    )
