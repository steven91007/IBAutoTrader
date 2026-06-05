"""
Generate option OI wall reports through a cutoff expiration date.

This is designed for larger ad-hoc scans where "first N expirations" is not
enough, but requesting every strike in the chain would be too noisy and slow.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import pandas as pd
from ib_async import Option, Stock

from ib_client import IBClient
from option_oi import GENERIC_TICKS, OptionOIAnalyzer, _df_to_markdown

log = logging.getLogger(__name__)


@dataclass
class ScanConfig:
    symbols: list[str]
    cutoff: str
    strikes_each_side: int = 25
    snapshot_wait: float = 5.0
    pause_between_expirations: float = 0.6
    exchange: str = "SMART"
    currency: str = "USD"


def _normalize_symbols(symbols: Iterable[str]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for symbol in symbols:
        value = str(symbol or "").strip().upper()
        if not value or value in seen:
            continue
        output.append(value)
        seen.add(value)
    return output


def _parse_expiration(value: str) -> datetime:
    return datetime.strptime(value, "%Y%m%d")


def _select_expirations(expirations: Iterable[str], cutoff: str) -> list[str]:
    cutoff_dt = _parse_expiration(cutoff)
    today = datetime.now().date()
    selected = []
    for expiration in sorted(expirations):
        try:
            expiration_dt = _parse_expiration(expiration)
        except ValueError:
            continue
        if expiration_dt.date() < today:
            continue
        if expiration_dt <= cutoff_dt:
            selected.append(expiration)
    return selected


async def _request_expiration_tickers(
    ib,
    contracts: list[Option],
    snapshot_wait: float,
):
    tickers = [ib.reqMktData(contract, GENERIC_TICKS, False, False) for contract in contracts]
    await asyncio.sleep(snapshot_wait)
    for contract in contracts:
        ib.cancelMktData(contract)
    return tickers


async def _fetch_symbol_until(
    analyzer: OptionOIAnalyzer,
    symbol: str,
    config: ScanConfig,
) -> tuple[pd.DataFrame, list[dict]]:
    skipped: list[dict] = []
    stock = Stock(symbol, config.exchange, config.currency)
    qualified = await analyzer.ib.qualifyContractsAsync(stock)
    if not qualified:
        skipped.append({"symbol": symbol, "expiration": "-", "reason": "Cannot qualify stock contract"})
        return pd.DataFrame(), skipped
    stock = qualified[0]

    try:
        underlying_price = await analyzer._get_underlying_price(stock)
    except Exception as exc:
        skipped.append({"symbol": symbol, "expiration": "-", "reason": f"Cannot get underlying price: {exc}"})
        return pd.DataFrame(), skipped

    chains = await analyzer.ib.reqSecDefOptParamsAsync(
        underlyingSymbol=stock.symbol,
        futFopExchange="",
        underlyingSecType=stock.secType,
        underlyingConId=stock.conId,
    )
    if not chains:
        skipped.append({"symbol": symbol, "expiration": "-", "reason": "No option chain returned"})
        return pd.DataFrame(), skipped

    chain_filter = type(
        "ChainFilter",
        (),
        {
            "exchange": config.exchange,
            "trading_class": None,
            "strikes_each_side": config.strikes_each_side,
        },
    )()
    chain = analyzer._select_chain(chains, chain_filter)
    expirations = _select_expirations(chain.expirations, config.cutoff)
    strikes = analyzer._select_strikes(chain.strikes, underlying_price, config.strikes_each_side)
    if not expirations:
        skipped.append({"symbol": symbol, "expiration": "-", "reason": "No expirations before cutoff"})
        return pd.DataFrame(), skipped
    if not strikes:
        skipped.append({"symbol": symbol, "expiration": "-", "reason": "No strikes selected"})
        return pd.DataFrame(), skipped

    frames = []
    for index, expiration in enumerate(expirations, start=1):
        print(
            f"[{symbol}] expiration {index}/{len(expirations)} {expiration}: "
            f"{len(strikes)} strikes around {underlying_price:.2f}",
            flush=True,
        )
        candidates = [
            Option(
                stock.symbol,
                expiration,
                float(strike),
                right,
                config.exchange,
                currency=stock.currency,
                tradingClass=getattr(chain, "tradingClass", None),
            )
            for strike in strikes
            for right in ("C", "P")
        ]
        try:
            contracts = await analyzer.ib.qualifyContractsAsync(*candidates)
        except Exception as exc:
            skipped.append({"symbol": symbol, "expiration": expiration, "reason": f"Qualify failed: {exc}"})
            continue

        contracts = [contract for contract in contracts if contract is not None and getattr(contract, "conId", 0)]
        if not contracts:
            skipped.append({"symbol": symbol, "expiration": expiration, "reason": "No qualified contracts"})
            continue

        tickers = await _request_expiration_tickers(
            analyzer.ib,
            contracts,
            snapshot_wait=config.snapshot_wait,
        )
        frame = analyzer._tickers_to_df(symbol, underlying_price, tickers)
        if frame.empty:
            skipped.append({"symbol": symbol, "expiration": expiration, "reason": "No ticker rows"})
        else:
            frames.append(frame)
        await asyncio.sleep(config.pause_between_expirations)

    if not frames:
        return pd.DataFrame(), skipped
    return pd.concat(frames, ignore_index=True), skipped


def _build_markdown(
    *,
    generated_at: datetime,
    config: ScanConfig,
    expiration_summary: pd.DataFrame,
    wall_by_expiration: pd.DataFrame,
    aggregate_wall: pd.DataFrame,
    strike_summary: pd.DataFrame,
    skipped: pd.DataFrame,
) -> str:
    lines = [
        "# Option Wall and OI Report",
        "",
        f"> Generated: {generated_at.strftime('%Y-%m-%d %H:%M:%S')}",
        f"> Symbols: {', '.join(config.symbols)}",
        f"> Expiration cutoff: {config.cutoff}",
        f"> Strikes: +/- {config.strikes_each_side} around current underlying price.",
        "",
        "## Expiration OI Summary",
        "",
        _df_to_markdown(expiration_summary, decimals=2),
        "",
        "## Wall Summary by Expiration",
        "",
        _df_to_markdown(wall_by_expiration, decimals=2),
        "",
        "## Aggregate Wall Summary",
        "",
        _df_to_markdown(aggregate_wall, decimals=2),
        "",
        "## Top Total OI Strikes",
        "",
        _df_to_markdown(
            strike_summary.sort_values(["symbol", "total_oi"], ascending=[True, False]),
            decimals=2,
            max_rows=80,
        ),
        "",
    ]
    if not skipped.empty:
        lines.extend(["## Skipped", "", _df_to_markdown(skipped, decimals=2), ""])
    return "\n".join(lines)


async def generate_option_wall_until_report(
    *,
    symbols: list[str],
    cutoff: str,
    host: str = "127.0.0.1",
    port: int = 7497,
    client_id: int = 107,
    output_dir: str = ".",
    strikes_each_side: int = 25,
    snapshot_wait: float = 5.0,
    pause_between_expirations: float = 0.6,
) -> Path | None:
    config = ScanConfig(
        symbols=_normalize_symbols(symbols),
        cutoff=cutoff,
        strikes_each_side=strikes_each_side,
        snapshot_wait=snapshot_wait,
        pause_between_expirations=pause_between_expirations,
    )
    if not config.symbols:
        raise ValueError("At least one symbol is required.")

    client = IBClient(
        host=host,
        port=port,
        client_id=client_id,
    )
    connected = await client.connect()
    if not connected:
        log.error("Failed to connect to TWS / IB Gateway.")
        return None

    try:
        analyzer = OptionOIAnalyzer(client.ib)
        raw_frames = []
        skipped_rows = []
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M")
        symbol_slug = "_".join(config.symbols)
        checkpoint_csv = output_path / f"option_wall_oi_checkpoint_{symbol_slug}_{config.cutoff}_{stamp}.csv"

        for symbol_index, symbol in enumerate(config.symbols, start=1):
            print(f"=== {symbol_index}/{len(config.symbols)} {symbol} ===", flush=True)
            try:
                frame, skipped = await _fetch_symbol_until(analyzer, symbol, config)
                if not frame.empty:
                    raw_frames.append(frame)
                    pd.concat(raw_frames, ignore_index=True).to_csv(
                        checkpoint_csv,
                        index=False,
                        encoding="utf-8",
                    )
                    print(f"Checkpoint saved: {checkpoint_csv.resolve()}", flush=True)
                skipped_rows.extend(skipped)
            except Exception as exc:
                log.exception("Failed to scan %s: %s", symbol, exc)
                skipped_rows.append({"symbol": symbol, "expiration": "-", "reason": str(exc)})

        if not raw_frames:
            log.warning("No option OI rows collected.")
            return None

        raw_all = pd.concat(raw_frames, ignore_index=True)
        strike_summary = analyzer.summarize_oi(raw_all)
        underlying = (
            raw_all.groupby(["symbol", "expiration", "strike"], as_index=False)["underlying_price"]
            .mean()
        )
        strike_summary = strike_summary.merge(underlying, on=["symbol", "expiration", "strike"], how="left")
        expiration_summary = analyzer.expiration_summary(raw_all)
        wall_by_expiration = analyzer.wall_summary_by_expiration(strike_summary)
        aggregate_wall = analyzer.aggregate_wall_summary(strike_summary)
        skipped = pd.DataFrame(skipped_rows)

        raw_csv = output_path / f"option_wall_oi_raw_{symbol_slug}_{config.cutoff}_{stamp}.csv"
        strike_csv = output_path / f"option_wall_oi_strikes_{symbol_slug}_{config.cutoff}_{stamp}.csv"
        wall_csv = output_path / f"option_wall_oi_walls_{symbol_slug}_{config.cutoff}_{stamp}.csv"
        report_path = output_path / f"option_wall_oi_{symbol_slug}_{config.cutoff}_{stamp}.md"

        raw_all.to_csv(raw_csv, index=False, encoding="utf-8")
        strike_summary.to_csv(strike_csv, index=False, encoding="utf-8")
        wall_by_expiration.to_csv(wall_csv, index=False, encoding="utf-8")
        report_path.write_text(
            _build_markdown(
                generated_at=datetime.now(),
                config=config,
                expiration_summary=expiration_summary,
                wall_by_expiration=wall_by_expiration,
                aggregate_wall=aggregate_wall,
                strike_summary=strike_summary,
                skipped=skipped,
            ),
            encoding="utf-8",
        )

        print(f"Raw OI CSV saved: {raw_csv.resolve()}")
        print(f"Strike OI CSV saved: {strike_csv.resolve()}")
        print(f"Wall CSV saved: {wall_csv.resolve()}")
        print(f"Markdown report saved: {report_path.resolve()}")
        return report_path
    finally:
        client.disconnect()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan option OI walls through an expiration cutoff date.")
    parser.add_argument("symbols", nargs="+")
    parser.add_argument("--cutoff", required=True, help="Expiration cutoff in YYYYMMDD, for example 20260930.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7497)
    parser.add_argument("--client-id", type=int, default=107)
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--strikes", type=int, default=25, help="Strikes each side around current price.")
    parser.add_argument("--snapshot-wait", type=float, default=5.0)
    parser.add_argument("--pause-between-expirations", type=float, default=0.6)
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = _parse_args()
    asyncio.run(
        generate_option_wall_until_report(
            symbols=args.symbols,
            cutoff=args.cutoff,
            host=args.host,
            port=args.port,
            client_id=args.client_id,
            output_dir=args.output_dir,
            strikes_each_side=args.strikes,
            snapshot_wait=args.snapshot_wait,
            pause_between_expirations=args.pause_between_expirations,
        )
    )
