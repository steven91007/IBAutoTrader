"""
Option open interest tools for Interactive Brokers via ib_async.

IB does not provide option OI as a historical bar field. OI is delivered as
market data on option contracts, usually through generic tick 101.
"""

import asyncio
import argparse
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import pandas as pd
from ib_async import IB, Option, Stock, Ticker
from ib_async.ib import StartupFetch

from historical_data import HistoricalDataFetcher
from ib_client import IBClient
from indicators import VolumeProfile

log = logging.getLogger(__name__)


GENERIC_TICKS = "100,101,106"
VP_HISTORY_MODES = (
    {"label": "TRADES_RTH", "what_to_show": "trades", "use_rth": True},
    {"label": "TRADES_ALL", "what_to_show": "trades", "use_rth": False},
    {"label": "ADJUSTED_RTH", "what_to_show": "adjusted", "use_rth": True},
)


@dataclass
class OptionChainFilter:
    """Controls how many option contracts are requested from IB."""

    max_expirations: int = 2
    strikes_each_side: int = 10
    exchange: str = "SMART"
    trading_class: str | None = None


class OptionOIAnalyzer:
    """Fetch option open interest and summarize it by expiration and strike."""

    def __init__(self, ib: IB):
        self.ib = ib

    async def fetch_stock_option_oi(
        self,
        symbol: str,
        max_expirations: int = 2,
        strikes_each_side: int = 10,
        snapshot_wait: float = 4.0,
        exchange: str = "SMART",
        currency: str = "USD",
        underlying_price: float | None = None,
    ) -> pd.DataFrame:
        """
        Fetch call/put OI for strikes around the current stock price.

        Returns columns:
        symbol, expiration, strike, right, open_interest, option_volume,
        implied_vol, bid, ask, last, underlying_price
        """
        stock = Stock(symbol, exchange, currency)
        qualified = await self.ib.qualifyContractsAsync(stock)
        if not qualified:
            raise RuntimeError(f"Cannot qualify stock contract: {symbol}")
        stock = qualified[0]

        underlying_price = self._positive_num_or_none(underlying_price)
        if underlying_price is None:
            underlying_price = await self._get_underlying_price(stock)
        chain_filter = OptionChainFilter(
            max_expirations=max_expirations,
            strikes_each_side=strikes_each_side,
            exchange=exchange,
        )
        contracts = await self._build_option_contracts(stock, underlying_price, chain_filter)
        if not contracts:
            return pd.DataFrame()

        tickers = await self._request_option_tickers(contracts, snapshot_wait=snapshot_wait)
        return self._tickers_to_df(symbol, underlying_price, tickers)

    async def _get_underlying_price(self, stock: Stock) -> float:
        ticker = self.ib.reqMktData(stock, "", False, False)
        try:
            await asyncio.sleep(2)
            price = self._first_valid(
                ticker.marketPrice(),
                ticker.last,
                ticker.close,
                ticker.bid,
                ticker.ask,
            )
        finally:
            self.ib.cancelMktData(stock)

        if price is not None:
            return float(price)

        price = await self._get_historical_close(stock, duration="1 D")
        if price is not None:
            log.warning(
                "No live market price for %s; using latest daily historical close: %.4f",
                stock.symbol,
                price,
            )
            return price

        price = await self._get_historical_close(stock, duration="5 D")
        if price is not None:
            log.warning(
                "No live market price for %s; using latest close from 5 D history: %.4f",
                stock.symbol,
                price,
            )
            return price

        raise RuntimeError(f"No market price or historical close for {stock.symbol}")

    async def _get_historical_close(self, stock: Stock, duration: str) -> float | None:
        fetcher = HistoricalDataFetcher(self.ib)
        bars = await fetcher.fetch_bars(
            contract=stock,
            duration=duration,
            bar_size="1d",
            what_to_show="trades",
            use_rth=True,
            timeout=20,
        )
        if bars.empty or "close" not in bars.columns:
            return None

        close_series = bars["close"].dropna()
        if close_series.empty:
            return None
        return float(close_series.iloc[-1])

    async def _build_option_contracts(
        self,
        stock: Stock,
        underlying_price: float,
        chain_filter: OptionChainFilter,
    ) -> list[Option]:
        chains = await self.ib.reqSecDefOptParamsAsync(
            underlyingSymbol=stock.symbol,
            futFopExchange="",
            underlyingSecType=stock.secType,
            underlyingConId=stock.conId,
        )
        if not chains:
            raise RuntimeError(f"No option chain returned for {stock.symbol}")

        chain = self._select_chain(chains, chain_filter)
        strikes = self._select_strikes(
            chain.strikes,
            underlying_price,
            chain_filter.strikes_each_side,
        )

        contracts: list[Option] = []
        valid_expirations = 0
        for expiration in sorted(chain.expirations):
            expiration_contracts: list[Option] = []
            for strike in strikes:
                for right in ("C", "P"):
                    expiration_contracts.append(
                        Option(
                            stock.symbol,
                            expiration,
                            float(strike),
                            right,
                            chain_filter.exchange,
                            currency=stock.currency,
                            tradingClass=getattr(chain, "tradingClass", None),
                        )
                    )

            qualified = await self.ib.qualifyContractsAsync(*expiration_contracts)
            qualified = [
                contract for contract in qualified
                if contract is not None and getattr(contract, "conId", 0)
            ]
            if not qualified:
                log.warning(
                    "No valid option contracts for %s %s near %.4f; trying next expiration",
                    stock.symbol,
                    expiration,
                    underlying_price,
                )
                continue

            contracts.extend(qualified)
            valid_expirations += 1
            if valid_expirations >= chain_filter.max_expirations:
                break

        return contracts

    @staticmethod
    def _select_chain(chains: Iterable, chain_filter: OptionChainFilter):
        chains = list(chains)
        if chain_filter.trading_class:
            for chain in chains:
                if chain.tradingClass == chain_filter.trading_class:
                    return chain

        for chain in chains:
            if chain.exchange == chain_filter.exchange:
                return chain

        for chain in chains:
            if chain.exchange == "SMART":
                return chain

        return chains[0]

    @staticmethod
    def _select_strikes(strikes: Iterable[float], price: float, each_side: int) -> list[float]:
        clean = sorted(float(s) for s in strikes if s and s > 0)
        if not clean:
            return []

        nearest_idx = min(range(len(clean)), key=lambda i: abs(clean[i] - price))
        start = max(0, nearest_idx - each_side)
        end = min(len(clean), nearest_idx + each_side + 1)
        return clean[start:end]

    async def _request_option_tickers(
        self,
        contracts: list[Option],
        snapshot_wait: float,
    ) -> list[Ticker]:
        tickers = [
            self.ib.reqMktData(contract, GENERIC_TICKS, False, False)
            for contract in contracts
        ]
        await asyncio.sleep(snapshot_wait)
        for contract in contracts:
            self.ib.cancelMktData(contract)
        return tickers

    @staticmethod
    def _tickers_to_df(symbol: str, underlying_price: float, tickers: list[Ticker]) -> pd.DataFrame:
        rows = []
        for ticker in tickers:
            contract = ticker.contract
            right = contract.right
            oi = ticker.callOpenInterest if right == "C" else ticker.putOpenInterest
            opt_volume = ticker.callVolume if right == "C" else ticker.putVolume

            rows.append(
                {
                    "symbol": symbol,
                    "expiration": contract.lastTradeDateOrContractMonth,
                    "strike": float(contract.strike),
                    "right": right,
                    "open_interest": OptionOIAnalyzer._num_or_none(oi),
                    "option_volume": OptionOIAnalyzer._num_or_none(opt_volume),
                    "implied_vol": OptionOIAnalyzer._num_or_none(ticker.impliedVolatility),
                    "bid": OptionOIAnalyzer._num_or_none(ticker.bid),
                    "ask": OptionOIAnalyzer._num_or_none(ticker.ask),
                    "last": OptionOIAnalyzer._num_or_none(ticker.last),
                    "underlying_price": underlying_price,
                }
            )

        df = pd.DataFrame(rows)
        if df.empty:
            return df
        return df.sort_values(["expiration", "strike", "right"]).reset_index(drop=True)

    @staticmethod
    def summarize_oi(df: pd.DataFrame) -> pd.DataFrame:
        """Create strike-level call/put OI, PCR, and max-pain style summaries."""
        if df.empty:
            return df

        pivot = (
            df.pivot_table(
                index=["symbol", "expiration", "strike"],
                columns="right",
                values="open_interest",
                aggfunc="sum",
            )
            .rename(columns={"C": "call_oi", "P": "put_oi"})
            .reset_index()
        )
        for col in ["call_oi", "put_oi"]:
            if col not in pivot.columns:
                pivot[col] = 0
            pivot[col] = pivot[col].fillna(0)

        pivot["total_oi"] = pivot["call_oi"] + pivot["put_oi"]
        pivot["put_call_ratio"] = pivot.apply(
            lambda r: r["put_oi"] / r["call_oi"] if r["call_oi"] else None,
            axis=1,
        )
        return pivot.sort_values(["expiration", "strike"]).reset_index(drop=True)

    @staticmethod
    def wall_summary_by_expiration(strike_summary: pd.DataFrame) -> pd.DataFrame:
        """Find call wall and put wall for each symbol and expiration."""
        if strike_summary.empty:
            return strike_summary

        rows = []
        for (symbol, expiration), group in strike_summary.groupby(["symbol", "expiration"]):
            call_wall = OptionOIAnalyzer._select_wall_row(group, "call_oi")
            put_wall = OptionOIAnalyzer._select_wall_row(group, "put_oi")
            rows.append(
                OptionOIAnalyzer._wall_row(
                    symbol=symbol,
                    expiration=expiration,
                    call_wall=call_wall,
                    put_wall=put_wall,
                )
            )
        return pd.DataFrame(rows).sort_values(["symbol", "expiration"]).reset_index(drop=True)

    @staticmethod
    def aggregate_wall_summary(strike_summary: pd.DataFrame) -> pd.DataFrame:
        """Find call wall and put wall after summing OI across expirations."""
        if strike_summary.empty:
            return strike_summary

        grouped = (
            strike_summary.groupby(["symbol", "strike"], as_index=False)
            .agg(
                call_oi=("call_oi", "sum"),
                put_oi=("put_oi", "sum"),
                underlying_price=("underlying_price", "mean"),
            )
        )

        rows = []
        for symbol, group in grouped.groupby("symbol"):
            call_wall = OptionOIAnalyzer._select_wall_row(group, "call_oi")
            put_wall = OptionOIAnalyzer._select_wall_row(group, "put_oi")
            rows.append(
                OptionOIAnalyzer._wall_row(
                    symbol=symbol,
                    expiration="ALL",
                    call_wall=call_wall,
                    put_wall=put_wall,
                )
            )
        return pd.DataFrame(rows).sort_values("symbol").reset_index(drop=True)

    @staticmethod
    def _select_wall_row(group: pd.DataFrame, oi_col: str) -> pd.Series:
        if group[oi_col].fillna(0).max() <= 0:
            empty_wall = group.iloc[0].copy()
            empty_wall["strike"] = None
            empty_wall[oi_col] = 0
            return empty_wall

        sort_cols = [oi_col]
        ascending = [False]

        sortable = group.copy()
        if "underlying_price" in sortable.columns:
            sortable["_distance_to_underlying"] = (
                sortable["strike"] - sortable["underlying_price"]
            ).abs()
            sort_cols.append("_distance_to_underlying")
            ascending.append(True)

        sort_cols.append("strike")
        ascending.append(True)
        return sortable.sort_values(sort_cols, ascending=ascending).iloc[0]

    @staticmethod
    def _wall_row(
        symbol: str,
        expiration: str,
        call_wall: pd.Series,
        put_wall: pd.Series,
    ) -> dict:
        call_oi = float(call_wall.get("call_oi", 0) or 0)
        put_oi = float(put_wall.get("put_oi", 0) or 0)
        net_wall_bias = call_oi - put_oi
        if net_wall_bias > 0:
            label = "CALL_HEAVY"
        elif net_wall_bias < 0:
            label = "PUT_HEAVY"
        else:
            label = "BALANCED"

        return {
            "symbol": symbol,
            "expiration": expiration,
            "call_wall_strike": call_wall.get("strike"),
            "call_wall_oi": call_oi,
            "put_wall_strike": put_wall.get("strike"),
            "put_wall_oi": put_oi,
            "net_wall_bias": net_wall_bias,
            "wall_bias_label": label,
        }

    @staticmethod
    def expiration_summary(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df

        summary = (
            df.groupby(["symbol", "expiration", "right"], as_index=False)["open_interest"]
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
        for col in ["call_oi", "put_oi"]:
            if col not in summary.columns:
                summary[col] = 0
            summary[col] = summary[col].fillna(0)

        summary["total_oi"] = summary["call_oi"] + summary["put_oi"]
        summary["put_call_ratio"] = summary.apply(
            lambda r: r["put_oi"] / r["call_oi"] if r["call_oi"] else None,
            axis=1,
        )
        return summary.sort_values(["symbol", "expiration"]).reset_index(drop=True)

    @staticmethod
    def _first_valid(*values):
        for value in values:
            valid = OptionOIAnalyzer._positive_num_or_none(value)
            if valid is not None:
                return valid
        return None

    @staticmethod
    def _num_or_none(value):
        try:
            if value is None or pd.isna(value):
                return None
            return float(value)
        except TypeError:
            return None

    @staticmethod
    def _positive_num_or_none(value):
        numeric = OptionOIAnalyzer._num_or_none(value)
        if numeric is None or numeric <= 0:
            return None
        return numeric


def _fmt_num(value, decimals: int = 0) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{value:,.{decimals}f}"


def _df_to_markdown(df: pd.DataFrame, decimals: int = 0, max_rows: int | None = None) -> str:
    if df.empty:
        return "_No data_"

    view = df.copy()
    if max_rows:
        view = view.head(max_rows)

    for col in view.columns:
        if pd.api.types.is_numeric_dtype(view[col]) and not pd.api.types.is_bool_dtype(view[col]):
            view[col] = view[col].map(lambda v: _fmt_num(v, decimals))

    columns = [str(col) for col in view.columns]
    rows = []
    for _, row in view.iterrows():
        rows.append([str(row[col]) if pd.notna(row[col]) else "-" for col in view.columns])

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _float_or_none(value) -> float | None:
    try:
        if value is None or pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _distance_pct(level, reference) -> float | None:
    level = _float_or_none(level)
    reference = _float_or_none(reference)
    if level is None or reference is None or reference == 0:
        return None
    return (level - reference) / reference * 100


def _price_vs_value_area(price, val, vah) -> str:
    price = _float_or_none(price)
    val = _float_or_none(val)
    vah = _float_or_none(vah)
    if price is None or val is None or vah is None:
        return "UNKNOWN"
    if price > vah:
        return "ABOVE_VALUE"
    if price < val:
        return "BELOW_VALUE"
    return "INSIDE_VALUE"


async def _fetch_volume_profile_summary(
    ib: IB,
    symbols: list[str],
    duration: str,
    bar_size: str,
    bins: int,
    value_area_pct: float,
    history_timeout: float,
) -> pd.DataFrame:
    fetcher = HistoricalDataFetcher(ib)
    rows = []

    for symbol in symbols:
        try:
            contract = Stock(symbol, "SMART", "USD")
            qualified = await ib.qualifyContractsAsync(contract)
            if qualified:
                contract = qualified[0]

            bars = pd.DataFrame()
            vp_source = None
            vp_status = "HISTORICAL_EMPTY_OR_TIMEOUT"

            for mode in VP_HISTORY_MODES:
                bars = await fetcher.fetch_bars(
                    contract=contract,
                    duration=duration,
                    bar_size=bar_size,
                    what_to_show=mode["what_to_show"],
                    use_rth=mode["use_rth"],
                    timeout=history_timeout,
                )
                if bars.empty:
                    vp_status = f"HISTORICAL_EMPTY_OR_TIMEOUT_{mode['label']}"
                    await asyncio.sleep(0.5)
                    continue

                if "volume" not in bars.columns or bars["volume"].fillna(0).sum() <= 0:
                    vp_status = f"HISTORICAL_NO_VOLUME_{mode['label']}"
                    bars = pd.DataFrame()
                    await asyncio.sleep(0.5)
                    continue

                vp_source = mode["label"]
                vp_status = "OK"
                break

            if bars.empty:
                rows.append({"symbol": symbol, "vp_status": vp_status})
                continue

            profile = VolumeProfile(bars, bins=bins, value_area_pct=value_area_pct)
            summary = profile.summary()
            rows.append(
                {
                    "symbol": symbol,
                    "last_close": bars["close"].iloc[-1],
                    "vp_source": vp_source,
                    "vp_bars": len(bars),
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

        await asyncio.sleep(0.5)

    return pd.DataFrame(rows)


def _strategy_reference_from_row(row: pd.Series) -> pd.Series:
    price = _float_or_none(row.get("last_close"))
    call_wall = _float_or_none(row.get("call_wall_strike"))
    put_wall = _float_or_none(row.get("put_wall_strike"))
    vah = _float_or_none(row.get("vp_vah"))
    val = _float_or_none(row.get("vp_val"))
    poc = _float_or_none(row.get("vp_poc"))
    bias = row.get("wall_bias_label", "UNKNOWN")
    price_area = row.get("price_vs_value_area", "UNKNOWN")
    call_near_vah = bool(row.get("call_wall_near_vah", False))
    put_near_val = bool(row.get("put_wall_near_val", False))

    if None in (price, call_wall, put_wall, vah, val, poc):
        return pd.Series(
            {
                "structure_signal": "INSUFFICIENT_DATA",
                "strategy_reference": "Volume profile or wall data is incomplete.",
                "risk_note": "Do not use this row without checking the raw data.",
            }
        )

    walls_bracket_value = put_wall <= val and call_wall >= vah
    price_near_poc = abs(price - poc) / price <= 0.01 if price else False

    if walls_bracket_value and price_area == "INSIDE_VALUE":
        signal = "RANGE_INSIDE_VALUE"
        strategy = (
            "Range reference: watch VAL/put wall as lower support and VAH/call wall "
            "as upper resistance; confirmation should come from price holding the level."
        )
        risk = "A clean break outside value area weakens the range setup."
    elif call_near_vah and bias == "CALL_HEAVY":
        signal = "UPPER_RESISTANCE_CONFLUENCE"
        strategy = (
            "Resistance reference: call wall is close to VAH, so rallies into that area "
            "may need stronger volume to continue."
        )
        risk = "If price accepts above VAH and the call wall, upside can extend quickly."
    elif put_near_val and bias == "PUT_HEAVY":
        signal = "LOWER_SUPPORT_CONFLUENCE"
        strategy = (
            "Support reference: put wall is close to VAL, so selloffs into that area "
            "may find support if price rejects lower levels."
        )
        risk = "If price accepts below VAL and the put wall, downside risk expands."
    elif price_area == "ABOVE_VALUE":
        signal = "ABOVE_VALUE_EXTENSION"
        strategy = (
            "Trend reference: price is above value area; monitor whether pullbacks hold VAH "
            "and whether the call wall caps upside."
        )
        risk = "Falling back into value area often turns the move into mean reversion."
    elif price_area == "BELOW_VALUE":
        signal = "BELOW_VALUE_EXTENSION"
        strategy = (
            "Weakness reference: price is below value area; monitor VAL/POC as rebound "
            "resistance and the put wall as downside pressure/support context."
        )
        risk = "A reclaim of VAL can reduce bearish follow-through."
    elif price_near_poc:
        signal = "BALANCED_AT_POC"
        strategy = (
            "Balance reference: price is near POC, so wait for acceptance above VAH or "
            "below VAL before treating either wall as directional."
        )
        risk = "Inside-value trades can chop around the highest-volume price."
    else:
        signal = "MIXED_CONTEXT"
        strategy = (
            "Mixed reference: compare price reaction at POC, VAH, VAL, call wall, and put wall; "
            "favor scenarios that line up with actual price acceptance."
        )
        risk = "OI walls can move after new option activity, so refresh data before trading."

    return pd.Series(
        {
            "structure_signal": signal,
            "strategy_reference": strategy,
            "risk_note": risk,
        }
    )


def _best_confluence_zone_from_row(
    row: pd.Series,
    confluence_threshold_pct: float,
) -> pd.Series:
    price = _float_or_none(row.get("last_close"))
    if price in (None, 0):
        return pd.Series(
            {
                "confluence_zone_low": None,
                "confluence_zone_high": None,
                "confluence_zone_mid": None,
                "confluence_zone_width_pct": None,
                "confluence_component_count": 0,
                "confluence_level_labels": "",
                "confluence_note": "No valid reference price for confluence zone.",
            }
        )

    levels = []
    for label, value in [
        ("VP_VAL", row.get("vp_val")),
        ("VP_POC", row.get("vp_poc")),
        ("VP_VAH", row.get("vp_vah")),
        ("PUT_WALL", row.get("put_wall_strike")),
        ("CALL_WALL", row.get("call_wall_strike")),
    ]:
        numeric = _float_or_none(value)
        if numeric is not None:
            levels.append((label, numeric))

    if not levels:
        return pd.Series(
            {
                "confluence_zone_low": None,
                "confluence_zone_high": None,
                "confluence_zone_mid": None,
                "confluence_zone_width_pct": None,
                "confluence_component_count": 0,
                "confluence_level_labels": "",
                "confluence_note": "No valid VP or wall levels for confluence zone.",
            }
        )

    sorted_levels = sorted(levels, key=lambda item: item[1])
    max_width_pct = confluence_threshold_pct * 100
    best_cluster = None

    for start_idx in range(len(sorted_levels)):
        for end_idx in range(start_idx, len(sorted_levels)):
            cluster = sorted_levels[start_idx : end_idx + 1]
            low = cluster[0][1]
            high = cluster[-1][1]
            mid = (low + high) / 2
            width_pct = abs((high - low) / price) * 100 if price else None
            if width_pct is None or width_pct > max_width_pct:
                continue

            distance_to_price_pct = abs((mid - price) / price) * 100
            candidate = {
                "cluster": cluster,
                "low": low,
                "high": high,
                "mid": mid,
                "width_pct": width_pct,
                "count": len(cluster),
                "distance_to_price_pct": distance_to_price_pct,
            }
            if best_cluster is None:
                best_cluster = candidate
                continue

            if candidate["count"] > best_cluster["count"]:
                best_cluster = candidate
            elif candidate["count"] == best_cluster["count"]:
                if candidate["width_pct"] < best_cluster["width_pct"]:
                    best_cluster = candidate
                elif candidate["width_pct"] == best_cluster["width_pct"]:
                    if candidate["distance_to_price_pct"] < best_cluster["distance_to_price_pct"]:
                        best_cluster = candidate

    if best_cluster is None:
        nearest_label, nearest_value = min(sorted_levels, key=lambda item: abs(item[1] - price))
        return pd.Series(
            {
                "confluence_zone_low": nearest_value,
                "confluence_zone_high": nearest_value,
                "confluence_zone_mid": nearest_value,
                "confluence_zone_width_pct": 0.0,
                "confluence_component_count": 1,
                "confluence_level_labels": nearest_label,
                "confluence_note": "No tight multi-level overlap; nearest single level shown.",
            }
        )

    labels = ", ".join(label for label, _ in best_cluster["cluster"])
    return pd.Series(
        {
            "confluence_zone_low": best_cluster["low"],
            "confluence_zone_high": best_cluster["high"],
            "confluence_zone_mid": best_cluster["mid"],
            "confluence_zone_width_pct": best_cluster["width_pct"],
            "confluence_component_count": best_cluster["count"],
            "confluence_level_labels": labels,
            "confluence_note": f"Best overlap within {max_width_pct:.2f}% width.",
        }
    )


def _combine_walls_with_volume_profile(
    aggregate_wall: pd.DataFrame,
    volume_profile: pd.DataFrame,
    confluence_threshold_pct: float,
) -> pd.DataFrame:
    if aggregate_wall.empty or volume_profile.empty:
        return pd.DataFrame()

    merged = aggregate_wall.merge(volume_profile, on="symbol", how="left")
    merged["price_vs_value_area"] = merged.apply(
        lambda r: _price_vs_value_area(r.get("last_close"), r.get("vp_val"), r.get("vp_vah")),
        axis=1,
    )
    merged["call_wall_to_vah_pct"] = merged.apply(
        lambda r: _distance_pct(r.get("call_wall_strike"), r.get("vp_vah")),
        axis=1,
    )
    merged["put_wall_to_val_pct"] = merged.apply(
        lambda r: _distance_pct(r.get("put_wall_strike"), r.get("vp_val")),
        axis=1,
    )
    merged["call_wall_near_vah"] = merged["call_wall_to_vah_pct"].map(
        lambda v: abs(v) <= confluence_threshold_pct * 100 if pd.notna(v) else False
    )
    merged["put_wall_near_val"] = merged["put_wall_to_val_pct"].map(
        lambda v: abs(v) <= confluence_threshold_pct * 100 if pd.notna(v) else False
    )
    merged["wall_range_width_pct"] = merged.apply(
        lambda r: (
            (r.get("call_wall_strike") - r.get("put_wall_strike")) / r.get("last_close") * 100
            if _float_or_none(r.get("call_wall_strike")) is not None
            and _float_or_none(r.get("put_wall_strike")) is not None
            and _float_or_none(r.get("last_close")) not in (None, 0)
            else None
        ),
        axis=1,
    )

    strategy_cols = merged.apply(_strategy_reference_from_row, axis=1)
    merged = pd.concat([merged, strategy_cols], axis=1)
    confluence_cols = merged.apply(
        lambda row: _best_confluence_zone_from_row(row, confluence_threshold_pct),
        axis=1,
    )
    merged = pd.concat([merged, confluence_cols], axis=1)

    columns = [
        "symbol",
        "last_close",
        "vp_poc",
        "vp_vah",
        "vp_val",
        "call_wall_strike",
        "call_wall_oi",
        "put_wall_strike",
        "put_wall_oi",
        "wall_bias_label",
        "price_vs_value_area",
        "call_wall_to_vah_pct",
        "put_wall_to_val_pct",
        "call_wall_near_vah",
        "put_wall_near_val",
        "wall_range_width_pct",
        "confluence_zone_low",
        "confluence_zone_high",
        "confluence_zone_mid",
        "confluence_zone_width_pct",
        "confluence_component_count",
        "confluence_level_labels",
        "confluence_note",
        "structure_signal",
        "strategy_reference",
        "risk_note",
    ]
    return merged[[col for col in columns if col in merged.columns]]


async def generate_portfolio_oi_report(
    host: str = "127.0.0.1",
    port: int = 7497,
    client_id: int = 7,
    output_dir: str = ".",
    max_expirations: int = 2,
    strikes_each_side: int = 10,
    snapshot_wait: float = 4.0,
    symbols: list[str] | None = None,
    include_volume_profile: bool = True,
    vp_duration: str = "200 D",
    vp_bar_size: str = "1d",
    vp_bins: int = 80,
    vp_value_area_pct: float = 0.70,
    vp_history_timeout: float = 20.0,
    confluence_threshold_pct: float = 0.01,
) -> Path | None:
    """Find stock positions in the IB portfolio and write an option OI report."""
    symbols = symbols or None
    symbol_mode = bool(symbols)
    client = IBClient(
        host=host,
        port=port,
        client_id=client_id,
        readonly=symbol_mode,
        fetch_fields=StartupFetch(0) if symbol_mode else None,
    )
    connected = await client.connect()
    if not connected:
        log.error("Cannot connect to IB. Check TWS / IB Gateway API settings.")
        return None

    try:
        portfolio = []
        if symbol_mode:
            stock_symbols = sorted({symbol.upper() for symbol in symbols if symbol})
        else:
            await asyncio.sleep(1)
            portfolio = client.get_portfolio()
            stock_symbols = sorted(
                {
                    item.contract.symbol
                    for item in portfolio
                    if item.contract.secType == "STK" and item.position != 0
                }
            )

        if not stock_symbols:
            if symbols:
                log.warning("No symbols were provided after normalization.")
            else:
                log.warning("No stock positions found in portfolio.")
            return None

        portfolio_prices = {}
        if portfolio:
            portfolio_prices = {
                item.contract.symbol: OptionOIAnalyzer._positive_num_or_none(item.marketPrice)
                for item in portfolio
                if item.contract.secType == "STK"
            }

        analyzer = OptionOIAnalyzer(client.ib)
        raw_frames = []
        summary_frames = []
        skipped = []

        for symbol in stock_symbols:
            log.info("Fetching option OI for %s", symbol)
            try:
                raw = await analyzer.fetch_stock_option_oi(
                    symbol=symbol,
                    max_expirations=max_expirations,
                    strikes_each_side=strikes_each_side,
                    snapshot_wait=snapshot_wait,
                    underlying_price=portfolio_prices.get(symbol),
                )
            except Exception as exc:
                log.exception("Failed to fetch option OI for %s: %s", symbol, exc)
                skipped.append({"symbol": symbol, "reason": str(exc)})
                continue

            if raw.empty:
                skipped.append({"symbol": symbol, "reason": "No option OI rows returned"})
                continue
            raw_frames.append(raw)
            summary_frames.append(analyzer.summarize_oi(raw))
            await asyncio.sleep(1)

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
        volume_profile_summary = pd.DataFrame()
        wall_vp_strategy = pd.DataFrame()

        if include_volume_profile:
            log.info(
                "Building volume profile: duration=%s bar_size=%s bins=%s",
                vp_duration,
                vp_bar_size,
                vp_bins,
            )
            volume_profile_summary = await _fetch_volume_profile_summary(
                client.ib,
                stock_symbols,
                duration=vp_duration,
                bar_size=vp_bar_size,
                bins=vp_bins,
                value_area_pct=vp_value_area_pct,
                history_timeout=vp_history_timeout,
            )
            wall_vp_strategy = _combine_walls_with_volume_profile(
                aggregate_wall,
                volume_profile_summary,
                confluence_threshold_pct=confluence_threshold_pct,
            )

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        md = [
            "# Portfolio Option OI Report",
            "",
            f"> Generated: {now}",
            f"> Expirations: first {max_expirations}; strikes: +/- {strikes_each_side} around current price.",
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
            "## Strike Summary",
            "",
        ]

        if include_volume_profile:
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
            strike_header = md[-2:]
            md = md[:-2]
            md.extend(
                [
                    "## Volume Profile Summary",
                    "",
                    (
                        f"> Volume profile: {vp_duration}, {vp_bar_size}, "
                        f"value area {vp_value_area_pct:.0%}, timeout {vp_history_timeout:.0f}s."
                    ),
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
                ]
            )
            md.extend(strike_header)

        for symbol in stock_symbols:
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
            md.extend(
                [
                    "## Skipped Symbols",
                    "",
                    _df_to_markdown(pd.DataFrame(skipped), decimals=2),
                    "",
                ]
            )

        output_path = Path(output_dir) / f"portfolio_option_oi_{datetime.now().strftime('%Y%m%d_%H%M')}.md"
        output_path.write_text("\n".join(md), encoding="utf-8")
        print(f"Option OI report saved: {output_path.resolve()}")
        return output_path
    finally:
        client.disconnect()


def _parse_args():
    parser = argparse.ArgumentParser(description="Generate option open interest report from IB portfolio.")
    parser.add_argument("symbols", nargs="*", help="Optional symbols to include, for example: AEHR AAPL NVDA")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7497)
    parser.add_argument("--client-id", type=int, default=7)
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--expirations", type=int, default=2)
    parser.add_argument("--strikes", type=int, default=10, help="Strikes each side around current price.")
    parser.add_argument("--snapshot-wait", type=float, default=4.0)
    parser.add_argument("--no-volume-profile", action="store_true", help="Skip volume profile and strategy sections.")
    parser.add_argument("--vp-duration", default="200 D", help="Historical duration for volume profile, e.g. '200 D'.")
    parser.add_argument("--vp-bar-size", default="1d", help="Historical bar size for volume profile, e.g. 5m, 1h, 1d.")
    parser.add_argument("--vp-bins", type=int, default=80, help="Number of price bins for volume profile.")
    parser.add_argument("--vp-value-area-pct", type=float, default=0.70, help="Value area percentage, e.g. 0.70.")
    parser.add_argument("--vp-history-timeout", type=float, default=20.0, help="Timeout in seconds for each volume profile historical data request.")
    parser.add_argument(
        "--confluence-threshold-pct",
        type=float,
        default=0.01,
        help="Wall/profile near-threshold as decimal, e.g. 0.01 means 1%.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = _parse_args()
    asyncio.run(
        generate_portfolio_oi_report(
            host=args.host,
            port=args.port,
            client_id=args.client_id,
            output_dir=args.output_dir,
            max_expirations=args.expirations,
            strikes_each_side=args.strikes,
            snapshot_wait=args.snapshot_wait,
            symbols=args.symbols or None,
            include_volume_profile=not args.no_volume_profile,
            vp_duration=args.vp_duration,
            vp_bar_size=args.vp_bar_size,
            vp_bins=args.vp_bins,
            vp_value_area_pct=args.vp_value_area_pct,
            vp_history_timeout=args.vp_history_timeout,
            confluence_threshold_pct=args.confluence_threshold_pct,
        )
    )
