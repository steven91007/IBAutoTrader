"""
Generate a volume-profile report for stock symbols via Interactive Brokers.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
from ib_async import Stock

from historical_data import HistoricalDataFetcher
from ib_client import IBClient
from indicators import VolumeProfile
from option_oi import _df_to_markdown


def _price_area(last_close: float | None, val: float | None, vah: float | None) -> str:
    if last_close is None or val is None or vah is None:
        return "UNKNOWN"
    if last_close > vah:
        return "ABOVE_VALUE"
    if last_close < val:
        return "BELOW_VALUE"
    return "INSIDE_VALUE"


async def fetch_symbol_volume_profile(
    client: IBClient,
    symbol: str,
    *,
    duration: str,
    bar_size: str,
    bins: int,
    value_area_pct: float,
    timeout: float,
    top_n: int,
) -> tuple[dict, pd.DataFrame]:
    stock = Stock(symbol.upper(), "SMART", "USD")
    qualified = await client.ib.qualifyContractsAsync(stock)
    if not qualified:
        raise RuntimeError(f"Cannot qualify stock contract: {symbol}")

    fetcher = HistoricalDataFetcher(client.ib)
    bars = await fetcher.fetch_bars(
        contract=qualified[0],
        duration=duration,
        bar_size=bar_size,
        what_to_show="trades",
        use_rth=True,
        timeout=timeout,
    )
    if bars.empty:
        raise RuntimeError(f"No historical bars returned for {symbol}")

    profile = VolumeProfile(bars, bins=bins, value_area_pct=value_area_pct)
    summary = profile.summary()
    last_close = float(bars["close"].dropna().iloc[-1]) if not bars["close"].dropna().empty else None
    row = {
        "symbol": symbol.upper(),
        "duration": duration,
        "bar_size": bar_size,
        "bars": len(bars),
        "start": str(bars.index.min()),
        "end": str(bars.index.max()),
        "last_close": last_close,
        "range_low": float(bars["low"].min()),
        "range_high": float(bars["high"].max()),
        "vp_poc": summary["POC"],
        "vp_vah": summary["VAH"],
        "vp_val": summary["VAL"],
        "vp_va_volume": summary["VA_volume"],
        "vp_total_volume": summary["total_volume"],
        "price_area": _price_area(last_close, summary["VAL"], summary["VAH"]),
    }
    top_levels = profile.top_levels(top_n).copy()
    top_levels.insert(0, "symbol", symbol.upper())
    top_levels["volume_pct"] = top_levels["volume"] / summary["total_volume"] * 100
    return row, top_levels


def _build_markdown(
    *,
    generated_at: datetime,
    summary: pd.DataFrame,
    top_levels: pd.DataFrame,
    value_area_pct: float,
) -> str:
    return "\n".join(
        [
            "# Volume Profile Report",
            "",
            f"> Generated: {generated_at.strftime('%Y-%m-%d %H:%M:%S')}",
            f"> Value area: {value_area_pct:.0%}",
            "",
            "## Summary",
            "",
            _df_to_markdown(summary, decimals=2),
            "",
            "## Top Volume Levels",
            "",
            _df_to_markdown(top_levels, decimals=2),
            "",
        ]
    )


async def generate_volume_profile_report(
    *,
    symbols: list[str],
    host: str = "127.0.0.1",
    port: int = 7497,
    client_id: int = 31,
    output_dir: str = ".",
    duration: str = "200 D",
    bar_size: str = "1d",
    bins: int = 80,
    value_area_pct: float = 0.70,
    timeout: float = 30.0,
    top_n: int = 15,
) -> Path | None:
    client = IBClient(host=host, port=port, client_id=client_id)
    connected = await client.connect()
    if not connected:
        logging.error("Failed to connect to TWS / IB Gateway.")
        return None

    try:
        rows = []
        levels = []
        for symbol in symbols:
            row, top_levels = await fetch_symbol_volume_profile(
                client,
                symbol,
                duration=duration,
                bar_size=bar_size,
                bins=bins,
                value_area_pct=value_area_pct,
                timeout=timeout,
                top_n=top_n,
            )
            rows.append(row)
            levels.append(top_levels)

        summary = pd.DataFrame(rows)
        top = pd.concat(levels, ignore_index=True) if levels else pd.DataFrame()
        markdown = _build_markdown(
            generated_at=datetime.now(),
            summary=summary,
            top_levels=top,
            value_area_pct=value_area_pct,
        )
        output_path = Path(output_dir) / f"volume_profile_{'_'.join(s.upper() for s in symbols)}_{datetime.now().strftime('%Y%m%d_%H%M')}.md"
        output_path.write_text(markdown, encoding="utf-8")
        print(markdown)
        print(f"Volume profile report saved: {output_path.resolve()}")
        return output_path
    finally:
        client.disconnect()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate stock volume-profile reports from IB historical bars.")
    parser.add_argument("symbols", nargs="+", help="Symbols to analyze, for example: TSLA NVDA")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7497)
    parser.add_argument("--client-id", type=int, default=31)
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--duration", default="200 D")
    parser.add_argument("--bar-size", default="1d")
    parser.add_argument("--bins", type=int, default=80)
    parser.add_argument("--value-area-pct", type=float, default=0.70)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--top-n", type=int, default=15)
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = _parse_args()
    asyncio.run(
        generate_volume_profile_report(
            symbols=args.symbols,
            host=args.host,
            port=args.port,
            client_id=args.client_id,
            output_dir=args.output_dir,
            duration=args.duration,
            bar_size=args.bar_size,
            bins=args.bins,
            value_area_pct=args.value_area_pct,
            timeout=args.timeout,
            top_n=args.top_n,
        )
    )
