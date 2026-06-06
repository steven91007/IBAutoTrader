from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from pathlib import Path

from ib_async import Stock

from historical_data import HistoricalDataFetcher
from ib_client import IBClient
from indicators import add_all_ma

log = logging.getLogger(__name__)


class PortfolioReportGenerator:
    def __init__(self, host="127.0.0.1", port=7497, client_id=2, output_dir="."):
        self.client = IBClient(host=host, port=port, client_id=client_id)
        self.output_dir = Path(output_dir)

    @staticmethod
    def _fmt(val):
        return "-" if val != val else f"{val:.2f}"

    @staticmethod
    def _trend(series, n=3):
        tail = series.dropna().tail(n)
        if len(tail) < 2:
            return "→"
        return "↑" if tail.iloc[-1] > tail.iloc[0] else "↓" if tail.iloc[-1] < tail.iloc[0] else "→"

    @staticmethod
    def _price_vs_ma(close, ma):
        if close != close or ma != ma:
            return ""
        return "↑" if close > ma else "↓"

    def _build_stock_section(self, symbol, df):
        if df.empty:
            return f"## {symbol}\n\n> No historical data.\n\n---\n"
        ma_cols = ["close", "sma_5", "sma_20", "sma_60", "ema_5", "ema_20", "ema_60", "vwap"]
        last = df.iloc[-1]
        close = last.get("close", float("nan"))
        lines = [f"## {symbol}\n", "### Moving Averages", "| Field | Value | Price vs MA | Trend |", "|------|-----:|:---:|:---:|"]
        labels = {"close": "Close", "sma_5": "SMA 5", "sma_20": "SMA 20", "sma_60": "SMA 60", "ema_5": "EMA 5", "ema_20": "EMA 20", "ema_60": "EMA 60", "vwap": "VWAP"}
        for col in ma_cols:
            if col not in df.columns:
                continue
            val = last.get(col, float("nan"))
            lines.append(f"| {labels.get(col, col)} | {self._fmt(val)} | {'' if col == 'close' else self._price_vs_ma(close, val)} | {self._trend(df[col]) if col != 'close' else self._trend(df['close'])} |")
        lines.append("\n### Recent Bars")
        recent = df[ma_cols].dropna(how="all").tail(10).copy()
        lines.append("| Date | " + " | ".join(ma_cols) + " |")
        lines.append("|------|" + "|".join(["---:"] * len(ma_cols)) + "|")
        for ts, row in recent.iterrows():
            lines.append(f"| {str(ts)[:19]} | " + " | ".join(self._fmt(row.get(c, float('nan'))) for c in ma_cols) + " |")
        lines.append("\n---\n")
        return "\n".join(lines)

    async def run(self):
        connected = await self.client.connect()
        if not connected:
            log.error("Failed to connect to TWS / IB Gateway.")
            return
        try:
            await asyncio.sleep(1)
            portfolio = self.client.get_portfolio()
            stocks = [item for item in portfolio if item.contract.secType == "STK"]
            if not stocks:
                log.warning("Portfolio contains no STK holdings.")
                return
            fetcher = HistoricalDataFetcher(self.client.ib)
            sections = []
            for item in stocks:
                symbol = item.contract.symbol
                currency = item.contract.currency or "USD"
                contract = Stock(symbol, "SMART", currency)
                df = await fetcher.fetch_bars(contract=contract, duration="200 D", bar_size="1 day", use_rth=True)
                if not df.empty:
                    df = add_all_ma(df, sma_periods=[5, 20, 60], ema_periods=[5, 20, 60], vwap=True)
                sections.append(self._build_stock_section(symbol, df))
                await asyncio.sleep(0.5)
            now = datetime.now().strftime("%Y-%m-%d %H:%M")
            md = ["# Portfolio MA Report", "", f"> Generated: {now} | Bar size: 1 day | Duration: 200 D", "", "## Holdings Summary", "", "| Symbol | Position | Avg Cost | Market Value | Unrealized PnL |", "|------|-----:|--------:|-----:|-----------:|"]
            for item in stocks:
                md.append(f"| {item.contract.symbol} | {item.position:,.0f} | {self._fmt(item.averageCost)} | {self._fmt(item.marketValue)} | {self._fmt(item.unrealizedPNL)} |")
            md.extend(["", "---", "", *sections])
            self.output_dir.mkdir(parents=True, exist_ok=True)
            output_path = self.output_dir / f"portfolio_ma_{datetime.now().strftime('%Y%m%d_%H%M')}.md"
            output_path.write_text("\n".join(md), encoding="utf-8")
            print(f"\nReport written: {output_path.resolve()}")
        finally:
            self.client.disconnect()


async def generate_report(**kwargs):
    await PortfolioReportGenerator(**kwargs).run()
