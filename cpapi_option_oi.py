"""
Option OI + volume profile report using IBKR Client Portal Web API.

Run the IBKR Client Portal Gateway first, then authenticate in the browser.
Default gateway URL: https://localhost:5000/v1/api
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from cpapi_client import CPAPIClient, CPAPIConfig, CPAPIError
from indicators import VolumeProfile
from option_oi import (
    OptionOIAnalyzer,
    _combine_walls_with_volume_profile,
    _df_to_markdown,
)

log = logging.getLogger(__name__)

SNAPSHOT_FIELDS = [31, 84, 86, 7089, 7633, 7638]


def _num_or_none(value) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(str(value).replace(",", "").replace("%", ""))
    except (TypeError, ValueError):
        return None


def _select_strikes(strikes: list[float], price: float, each_side: int) -> list[float]:
    clean = sorted(float(strike) for strike in strikes if strike and strike > 0)
    if not clean:
        return []
    nearest_idx = min(range(len(clean)), key=lambda i: abs(clean[i] - price))
    start = max(0, nearest_idx - each_side)
    end = min(len(clean), nearest_idx + each_side + 1)
    return clean[start:end]


def _first_valid_price(snapshot_rows: list[dict]) -> float | None:
    if not snapshot_rows:
        return None
    row = snapshot_rows[0]
    bid = _num_or_none(row.get("84"))
    ask = _num_or_none(row.get("86"))
    for value in (row.get("31"), row.get("7296")):
        price = _num_or_none(value)
        if price and price > 0:
            return price
    if bid and ask and bid > 0 and ask > 0:
        return (bid + ask) / 2
    return None


def _option_expiration(contract: dict, fallback_month: str) -> str:
    for key in ("maturityDate", "lastTradingDay", "lastTradeDateOrContractMonth", "expiry"):
        value = contract.get(key)
        if value:
            return str(value).replace("-", "")
    return fallback_month


def _option_conid(contract: dict) -> int | None:
    for key in ("conid", "conId"):
        value = contract.get(key)
        if value:
            return int(value)
    return None


def _build_option_contracts(
    client: CPAPIClient,
    symbol: str,
    underlying_conid: int,
    months: list[str],
    underlying_price: float,
    max_expirations: int,
    strikes_each_side: int,
    exchange: str,
) -> list[dict]:
    contracts: list[dict] = []
    valid_expirations: set[str] = set()

    for month in months:
        strikes_payload = client.option_strikes(underlying_conid, month, exchange=exchange)
        strikes = sorted(set(strikes_payload.get("call", [])) | set(strikes_payload.get("put", [])))
        selected_strikes = _select_strikes(strikes, underlying_price, strikes_each_side)
        if not selected_strikes:
            continue

        for strike in selected_strikes:
            for right in ("C", "P"):
                for contract in client.option_info(
                    underlying_conid,
                    month,
                    strike,
                    right,
                    exchange=exchange,
                ):
                    conid = _option_conid(contract)
                    if not conid:
                        continue
                    expiration = _option_expiration(contract, month)
                    contract["symbol"] = symbol
                    contract["right"] = right
                    contract["strike"] = float(strike)
                    contract["expiration"] = expiration
                    contracts.append(contract)
                    valid_expirations.add(expiration)

        if len(valid_expirations) >= max_expirations:
            allowed = sorted(valid_expirations)[:max_expirations]
            return [c for c in contracts if c["expiration"] in allowed]

        time.sleep(0.5)

    return contracts


def _contracts_to_oi_frame(
    symbol: str,
    contracts: list[dict],
    snapshots: list[dict],
    underlying_price: float,
) -> pd.DataFrame:
    by_conid = {str(row.get("conid")): row for row in snapshots}
    rows = []
    for contract in contracts:
        conid = _option_conid(contract)
        if not conid:
            continue
        snapshot = by_conid.get(str(conid), {})
        rows.append(
            {
                "symbol": symbol,
                "expiration": contract["expiration"],
                "strike": float(contract["strike"]),
                "right": contract["right"],
                "open_interest": _num_or_none(snapshot.get("7638")),
                "option_volume": _num_or_none(snapshot.get("7089")),
                "implied_vol": _num_or_none(snapshot.get("7633")),
                "bid": _num_or_none(snapshot.get("84")),
                "ask": _num_or_none(snapshot.get("86")),
                "last": _num_or_none(snapshot.get("31")),
                "underlying_price": underlying_price,
                "conid": conid,
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["expiration", "strike", "right"]).reset_index(drop=True)


def _fetch_stock_option_oi(
    client: CPAPIClient,
    symbol: str,
    max_expirations: int,
    strikes_each_side: int,
    snapshot_wait: float,
    exchange: str,
) -> pd.DataFrame:
    underlying_conid, months = client.option_months(symbol)
    stock_snapshot = client.market_snapshot([underlying_conid], [31, 84, 86, 7296])
    underlying_price = _first_valid_price(stock_snapshot)
    if underlying_price is None:
        history = client.historical_bars(underlying_conid, period="5d", bar="1d", exchange=exchange)
        if history.empty:
            raise CPAPIError(f"No market price or historical close for {symbol}")
        underlying_price = float(history["close"].dropna().iloc[-1])

    contracts = _build_option_contracts(
        client=client,
        symbol=symbol,
        underlying_conid=underlying_conid,
        months=months,
        underlying_price=underlying_price,
        max_expirations=max_expirations,
        strikes_each_side=strikes_each_side,
        exchange=exchange,
    )
    conids = [_option_conid(contract) for contract in contracts]
    conids = [conid for conid in conids if conid]
    if not conids:
        return pd.DataFrame()

    client.market_snapshot(conids, SNAPSHOT_FIELDS)
    time.sleep(snapshot_wait)
    snapshots = client.market_snapshot(conids, SNAPSHOT_FIELDS)
    return _contracts_to_oi_frame(symbol, contracts, snapshots, underlying_price)


def _volume_profile_for_symbols(
    client: CPAPIClient,
    symbols: list[str],
    period: str,
    bar: str,
    bins: int,
    value_area_pct: float,
    exchange: str,
) -> pd.DataFrame:
    rows = []
    for symbol in symbols:
        try:
            conid = client.stock_conid(symbol)
            bars = client.historical_bars(
                conid,
                period=period,
                bar=bar,
                exchange=exchange,
                outside_rth=False,
                source="Trades",
            )
            if bars.empty:
                rows.append({"symbol": symbol, "vp_status": "NO_BARS"})
                continue
            profile = VolumeProfile(bars, bins=bins, value_area_pct=value_area_pct)
            summary = profile.summary()
            rows.append(
                {
                    "symbol": symbol,
                    "last_close": bars["close"].iloc[-1],
                    "vp_poc": summary["POC"],
                    "vp_vah": summary["VAH"],
                    "vp_val": summary["VAL"],
                    "vp_va_volume": summary["VA_volume"],
                    "vp_total_volume": summary["total_volume"],
                    "vp_status": "OK",
                }
            )
        except Exception as exc:
            log.exception("Failed to build volume profile for %s: %s", symbol, exc)
            rows.append({"symbol": symbol, "vp_status": str(exc)})
    return pd.DataFrame(rows)


def generate_cpapi_option_oi_report(
    symbols: list[str] | None = None,
    account_id: str | None = None,
    base_url: str = "https://localhost:5000/v1/api",
    output_dir: str = ".",
    max_expirations: int = 2,
    strikes_each_side: int = 10,
    snapshot_wait: float = 4.0,
    exchange: str = "SMART",
    vp_period: str = "30d",
    vp_bar: str = "1h",
    vp_bins: int = 80,
    vp_value_area_pct: float = 0.70,
    confluence_threshold_pct: float = 0.01,
) -> Path | None:
    client = CPAPIClient(CPAPIConfig(base_url=base_url))
    status = client.auth_status()
    if not status.get("authenticated"):
        raise CPAPIError(
            "Client Portal Gateway is reachable but not authenticated. "
            "Open the gateway URL in a browser and finish login/2FA first."
        )
    client.iserver_accounts()

    if not symbols:
        positions = client.stock_positions(account_id=account_id)
        symbols = sorted({row.get("ticker") or row.get("contractDesc") for row in positions if row})
        symbols = [symbol for symbol in symbols if symbol]
    symbols = [symbol.upper() for symbol in symbols or []]
    if not symbols:
        log.warning("No symbols provided and no stock positions found.")
        return None

    analyzer = OptionOIAnalyzer(None)
    raw_frames = []
    summary_frames = []
    skipped = []

    for symbol in symbols:
        log.info("Fetching CPAPI option OI for %s", symbol)
        try:
            raw = _fetch_stock_option_oi(
                client,
                symbol=symbol,
                max_expirations=max_expirations,
                strikes_each_side=strikes_each_side,
                snapshot_wait=snapshot_wait,
                exchange=exchange,
            )
        except Exception as exc:
            log.exception("Failed to fetch CPAPI option OI for %s: %s", symbol, exc)
            skipped.append({"symbol": symbol, "reason": str(exc)})
            continue

        if raw.empty:
            skipped.append({"symbol": symbol, "reason": "No option OI rows returned"})
            continue
        raw_frames.append(raw)
        summary_frames.append(analyzer.summarize_oi(raw))

    if not raw_frames:
        log.warning("No option OI data returned.")
        return None

    raw_all = pd.concat(raw_frames, ignore_index=True)
    strike_summary = pd.concat(summary_frames, ignore_index=True)
    underlying_prices = (
        raw_all.groupby(["symbol", "expiration", "strike"], as_index=False)["underlying_price"]
        .mean()
    )
    strike_summary = strike_summary.merge(
        underlying_prices,
        on=["symbol", "expiration", "strike"],
        how="left",
    )
    expiration_summary = analyzer.expiration_summary(raw_all)
    wall_by_expiration = analyzer.wall_summary_by_expiration(strike_summary)
    aggregate_wall = analyzer.aggregate_wall_summary(strike_summary)
    volume_profile_summary = _volume_profile_for_symbols(
        client,
        symbols=symbols,
        period=vp_period,
        bar=vp_bar,
        bins=vp_bins,
        value_area_pct=vp_value_area_pct,
        exchange=exchange,
    )
    wall_vp_strategy = _combine_walls_with_volume_profile(
        aggregate_wall,
        volume_profile_summary,
        confluence_threshold_pct=confluence_threshold_pct,
    )
    confluence_summary = wall_vp_strategy[
        [
            "symbol",
            "last_close",
            "confluence_zone_low",
            "confluence_zone_high",
            "confluence_zone_mid",
            "confluence_zone_width_pct",
            "confluence_component_count",
            "confluence_level_labels",
            "confluence_note",
        ]
    ].copy() if not wall_vp_strategy.empty else pd.DataFrame()

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    md = [
        "# CPAPI Option OI Report",
        "",
        f"> Generated: {now}",
        f"> Source: IBKR Client Portal Web API ({base_url})",
        f"> Expirations: first {max_expirations}; strikes: +/- {strikes_each_side}.",
        "",
        "## Expiration Summary",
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
        "## Volume Profile Summary",
        "",
        f"> Volume profile: {vp_period}, {vp_bar}, value area {vp_value_area_pct:.0%}.",
        "",
        _df_to_markdown(volume_profile_summary, decimals=2),
        "",
        "## Best Confluence Zone",
        "",
        "> Tightest overlap among VP levels and option walls.",
        "",
        _df_to_markdown(confluence_summary, decimals=2),
        "",
        "## Wall + Volume Profile Strategy Reference",
        "",
        "> Research reference only. This is not financial advice or an automated trade signal.",
        "",
        _df_to_markdown(wall_vp_strategy, decimals=2),
        "",
        "## Strike Summary",
        "",
    ]

    for symbol in symbols:
        symbol_summary = strike_summary[strike_summary["symbol"] == symbol]
        if symbol_summary.empty:
            continue
        md.extend(
            [
                f"### {symbol}",
                "",
                _df_to_markdown(symbol_summary, decimals=2),
                "",
                "Top total OI strikes:",
                "",
                _df_to_markdown(
                    symbol_summary.sort_values("total_oi", ascending=False),
                    decimals=2,
                    max_rows=10,
                ),
                "",
            ]
        )

    if skipped:
        md.extend(["## Skipped Symbols", "", _df_to_markdown(pd.DataFrame(skipped), decimals=2), ""])

    output_path = Path(output_dir) / f"cpapi_option_oi_{datetime.now().strftime('%Y%m%d_%H%M')}.md"
    output_path.write_text("\n".join(md), encoding="utf-8")
    print(f"CPAPI option OI report saved: {output_path.resolve()}")
    return output_path


def _parse_args():
    parser = argparse.ArgumentParser(description="Generate option OI report via IBKR Client Portal Web API.")
    parser.add_argument("symbols", nargs="*", help="Optional symbols to include, for example: AEHR AAPL NVDA")
    parser.add_argument("--base-url", default="https://localhost:5000/v1/api")
    parser.add_argument("--account-id", default=None)
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--expirations", type=int, default=2)
    parser.add_argument("--strikes", type=int, default=10, help="Strikes each side around current price.")
    parser.add_argument("--snapshot-wait", type=float, default=4.0)
    parser.add_argument("--exchange", default="SMART")
    parser.add_argument("--vp-period", default="30d")
    parser.add_argument("--vp-bar", default="1h")
    parser.add_argument("--vp-bins", type=int, default=80)
    parser.add_argument("--vp-value-area-pct", type=float, default=0.70)
    parser.add_argument("--confluence-threshold-pct", type=float, default=0.01)
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = _parse_args()
    generate_cpapi_option_oi_report(
        symbols=args.symbols or None,
        account_id=args.account_id,
        base_url=args.base_url,
        output_dir=args.output_dir,
        max_expirations=args.expirations,
        strikes_each_side=args.strikes,
        snapshot_wait=args.snapshot_wait,
        exchange=args.exchange,
        vp_period=args.vp_period,
        vp_bar=args.vp_bar,
        vp_bins=args.vp_bins,
        vp_value_area_pct=args.vp_value_area_pct,
        confluence_threshold_pct=args.confluence_threshold_pct,
    )
