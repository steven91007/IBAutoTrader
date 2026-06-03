"""
歷史資料 & 交易量查詢模組
支援：K 棒歷史資料、每日交易量、即時串流歷史 (keepUpToDate)
"""

import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional
import pandas as pd
from ib_async import IB, Contract, BarData, BarDataList

log = logging.getLogger(__name__)

DELAYED_MARKET_DATA_TYPES = (
    (3, "DELAYED"),
    (4, "DELAYED_FROZEN"),
)


# ── 可選的 barSize 對應表 ──────────────────────────────────────────────── #
BAR_SIZES = {
    "1s"  : "1 secs",
    "5s"  : "5 secs",
    "10s" : "10 secs",
    "15s" : "15 secs",
    "30s" : "30 secs",
    "1m"  : "1 min",
    "2m"  : "2 mins",
    "3m"  : "3 mins",
    "5m"  : "5 mins",
    "10m" : "10 mins",
    "15m" : "15 mins",
    "20m" : "20 mins",
    "30m" : "30 mins",
    "1h"  : "1 hour",
    "2h"  : "2 hours",
    "3h"  : "3 hours",
    "4h"  : "4 hours",
    "8h"  : "8 hours",
    "1d"  : "1 day",
    "1w"  : "1 week",
    "1mo" : "1 month",
}

# ── 可選的 whatToShow ─────────────────────────────────────────────────── #
WHAT_TO_SHOW = {
    "trades"   : "TRADES",        # 成交價（含量）
    "midpoint" : "MIDPOINT",      # 中間價
    "bid"      : "BID",
    "ask"      : "ASK",
    "bid_ask"  : "BID_ASK",
    "adjusted" : "ADJUSTED_LAST", # 股票除權除息調整後
    "schedule" : "SCHEDULE",      # 交易時段資訊
}


class HistoricalDataFetcher:
    """歷史 K 棒 & 交易量查詢"""

    def __init__(self, ib: IB):
        self.ib = ib

    # ------------------------------------------------------------------ #
    #  基礎查詢                                                             #
    # ------------------------------------------------------------------ #

    async def fetch_bars(
        self,
        contract: Contract,
        duration: str = "1 D",
        bar_size: str = "5m",
        what_to_show: str = "trades",
        end_datetime: str = "",
        use_rth: bool = True,
        keep_up_to_date: bool = False,
        timeout: float = 60,
    ) -> pd.DataFrame:
        """
        取得歷史 K 棒資料，回傳 DataFrame。

        Parameters
        ----------
        contract      : IB 合約物件 (Stock / Future / Forex …)
        duration      : 資料長度，例如 '1 D', '5 D', '1 W', '1 M', '1 Y'
        bar_size      : K 棒週期，對應 BAR_SIZES 的 key（'1m', '5m', '1h', '1d' …）
        what_to_show  : 資料類型，對應 WHAT_TO_SHOW 的 key（'trades', 'bid', 'ask' …）
        end_datetime  : 結束時間，格式 'YYYYMMDD HH:MM:SS [tz]'，空字串表示現在
        use_rth       : True = 只取正常交易時段；False = 含盤前盤後
        keep_up_to_date: True = 保持即時串流更新（非同步，適合監控最新 K 棒）

        Returns
        -------
        pd.DataFrame  columns: date, open, high, low, close, volume, barCount, average
        """
        bar_size_str   = BAR_SIZES.get(bar_size, bar_size)
        what_show_str  = WHAT_TO_SHOW.get(what_to_show, what_to_show.upper())

        log.info(
            f"查詢歷史資料: {contract.symbol} | {duration} | {bar_size_str} | {what_show_str}"
        )

        bars = await self._request_bars(
            contract=contract,
            end_datetime=end_datetime,
            duration=duration,
            bar_size=bar_size_str,
            what_to_show=what_show_str,
            use_rth=use_rth,
            keep_up_to_date=keep_up_to_date,
            timeout=timeout,
        )

        if not bars and not keep_up_to_date:
            for market_data_type, label in DELAYED_MARKET_DATA_TYPES:
                log.info(
                    "No historical bars for %s; retrying with market data type %s (%s)",
                    contract.symbol,
                    market_data_type,
                    label,
                )
                self.ib.reqMarketDataType(market_data_type)
                await asyncio.sleep(0.5)
                bars = await self._request_bars(
                    contract=contract,
                    end_datetime=end_datetime,
                    duration=duration,
                    bar_size=bar_size_str,
                    what_to_show=what_show_str,
                    use_rth=use_rth,
                    keep_up_to_date=keep_up_to_date,
                    timeout=timeout,
                )
                if bars:
                    break

        if not bars:
            log.warning(f"查無資料: {contract.symbol}")
            return pd.DataFrame()

        return self._bars_to_df(bars)

    # ------------------------------------------------------------------ #
    #  交易量專用查詢                                                        #
    # ------------------------------------------------------------------ #

    async def fetch_volume(
        self,
        contract: Contract,
        duration: str = "1 D",
        bar_size: str = "5m",
        use_rth: bool = True,
        timeout: float = 60,
    ) -> pd.DataFrame:
        """
        取得歷史 K 棒並只回傳 [date, volume, barCount] 欄位。
        等同 fetch_bars(..., what_to_show='trades') 再篩選欄位。
        """
        df = await self.fetch_bars(
            contract=contract,
            duration=duration,
            bar_size=bar_size,
            what_to_show="trades",
            use_rth=use_rth,
            timeout=timeout,
        )
        if df.empty:
            return df
        cols = [c for c in ["date", "volume", "barCount", "average"] if c in df.columns]
        return df[cols]

    async def fetch_daily_volume(
        self,
        contract: Contract,
        days: int = 30,
        use_rth: bool = True,
        timeout: float = 60,
    ) -> pd.DataFrame:
        """
        取得最近 N 個交易日的每日交易量。
        回傳 DataFrame columns: date, volume
        """
        df = await self.fetch_bars(
            contract=contract,
            duration=f"{days} D",
            bar_size="1d",
            what_to_show="trades",
            use_rth=use_rth,
            timeout=timeout,
        )
        if df.empty:
            return df
        return df[["volume", "close"]].copy()

    # ------------------------------------------------------------------ #
    #  即時串流歷史（keepUpToDate）                                          #
    # ------------------------------------------------------------------ #

    def subscribe_live_bars(
        self,
        contract: Contract,
        duration: str = "1 D",
        bar_size: str = "5m",
        what_to_show: str = "trades",
        use_rth: bool = True,
        on_update=None,
    ) -> BarDataList:
        """
        啟動「歷史資料 + 即時串流更新」模式。
        每當最新 K 棒有更新就呼叫 on_update(bars: BarDataList)。

        注意：此函式為同步，要在 IB event loop 執行環境下使用。
        """
        bar_size_str  = BAR_SIZES.get(bar_size, bar_size)
        what_show_str = WHAT_TO_SHOW.get(what_to_show, what_to_show.upper())

        bars: BarDataList = self.ib.reqHistoricalData(
            contract=contract,
            endDateTime="",
            durationStr=duration,
            barSizeSetting=bar_size_str,
            whatToShow=what_show_str,
            useRTH=use_rth,
            formatDate=1,
            keepUpToDate=True,
        )

        if on_update:
            bars.updateEvent += lambda b: on_update(b)

        log.info(f"已訂閱即時 K 棒串流: {contract.symbol} | {bar_size_str}")
        return bars

    # ------------------------------------------------------------------ #
    #  多商品批次查詢                                                        #
    # ------------------------------------------------------------------ #

    async def fetch_multiple(
        self,
        contracts: list[Contract],
        duration: str = "1 D",
        bar_size: str = "5m",
        what_to_show: str = "trades",
        use_rth: bool = True,
    ) -> dict[str, pd.DataFrame]:
        """
        並行查詢多個合約的歷史資料。
        回傳 {symbol: DataFrame}
        """
        tasks = {
            c.symbol: self.fetch_bars(c, duration, bar_size, what_to_show, use_rth=use_rth)
            for c in contracts
        }
        results = await asyncio.gather(*tasks.values(), return_exceptions=True)
        output = {}
        for symbol, result in zip(tasks.keys(), results):
            if isinstance(result, Exception):
                log.error(f"查詢失敗 {symbol}: {result}")
                output[symbol] = pd.DataFrame()
            else:
                output[symbol] = result
        return output

    # ------------------------------------------------------------------ #
    #  內部工具                                                             #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _bars_to_df(bars: BarDataList) -> pd.DataFrame:
        """將 IB BarDataList 轉換成 pandas DataFrame"""
        rows = []
        for bar in bars:
            rows.append({
                "date"    : bar.date,
                "open"    : bar.open,
                "high"    : bar.high,
                "low"     : bar.low,
                "close"   : bar.close,
                "volume"  : bar.volume,
                "barCount": bar.barCount,
                "average" : bar.average,
            })
        df = pd.DataFrame(rows)
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date")
        return df

    async def _request_bars(
        self,
        contract: Contract,
        end_datetime: str,
        duration: str,
        bar_size: str,
        what_to_show: str,
        use_rth: bool,
        keep_up_to_date: bool,
        timeout: float,
    ) -> BarDataList:
        return await self.ib.reqHistoricalDataAsync(
            contract=contract,
            endDateTime=end_datetime,
            durationStr=duration,
            barSizeSetting=bar_size,
            whatToShow=what_to_show,
            useRTH=use_rth,
            formatDate=1,
            keepUpToDate=keep_up_to_date,
            timeout=timeout,
        )
