"""
IB Autotrader - 使用範例
示範：連線、取得歷史資料、交易量、即時報價串流
"""

import asyncio
import logging
from ib_async import Stock, Future, Forex
from ib_client import IBClient
from historical_data import HistoricalDataFetcher
from indicators import add_all_ma, VolumeProfile

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════════ #
#  範例 1：取得歷史 K 棒資料                                                 #
# ════════════════════════════════════════════════════════════════════════ #

async def example_historical(client: IBClient):
    fetcher = HistoricalDataFetcher(client.ib)
    contract = client.make_stock("AAPL")

    # 取得過去 5 天的 5 分鐘 K 棒
    df = await fetcher.fetch_bars(
        contract=contract,
        duration="5 D",
        bar_size="5m",
        what_to_show="trades",
        use_rth=True,
    )

    print("\n=== AAPL 歷史 5m K 棒 (最後 10 筆) ===")
    print(df.tail(10).to_string())
    return df


# ════════════════════════════════════════════════════════════════════════ #
#  範例 2：取得每日交易量                                                     #
# ════════════════════════════════════════════════════════════════════════ #

async def example_volume(client: IBClient):
    fetcher = HistoricalDataFetcher(client.ib)
    contract = client.make_stock("AAPL")

    # 最近 30 個交易日的每日成交量
    df = await fetcher.fetch_daily_volume(contract, days=30)

    print("\n=== AAPL 每日交易量 (最後 10 筆) ===")
    print(df.tail(10).to_string())

    # 5 分鐘級別的交易量
    df_5m = await fetcher.fetch_volume(
        contract=contract,
        duration="2 D",
        bar_size="5m",
    )
    print("\n=== AAPL 5m 交易量 (最後 10 筆) ===")
    print(df_5m.tail(10).to_string())


# ════════════════════════════════════════════════════════════════════════ #
#  範例 3：均線 + Volume Profile                                             #
# ════════════════════════════════════════════════════════════════════════ #

async def example_indicators(client: IBClient):
    fetcher  = HistoricalDataFetcher(client.ib)
    contract = client.make_stock("NVDA")

    # 取 10 天 5m K 棒
    df = await fetcher.fetch_bars(
        contract=contract,
        duration="60 D",
        bar_size="1h",
        use_rth=True,
    )

    # ── 均線 ──────────────────────────────────────────────────────────── #
    df = add_all_ma(df, sma_periods=[5, 20, 60], ema_periods=[5, 20, 60], vwap=True)

    print("\n=== AAPL 均線 (最後 5 筆) ===")
    ma_cols = ["close", "sma_5", "sma_20", "sma_60", "ema_5", "ema_20", "ema_60", "vwap"]
    print(df[[c for c in ma_cols if c in df.columns]].tail(5).to_string())

    # ── Volume Profile ─────────────────────────────────────────────────── #
    vp = VolumeProfile(df, bins=100, value_area_pct=0.70)
    vp.print_summary()


# ════════════════════════════════════════════════════════════════════════ #
#  範例 4：即時報價串流                                                       #
# ════════════════════════════════════════════════════════════════════════ #

async def example_realtime(client: IBClient):
    contract = client.make_stock("AAPL")  # noqa

    def on_tick(ticker):
        print(
            f"[即時] {ticker.contract.symbol} | "
            f"bid={ticker.bid:.2f} ask={ticker.ask:.2f} "
            f"last={ticker.last} vol={ticker.volume}"
        )

    client.subscribe_market_data(contract, on_tick=on_tick)

    print("\n=== 即時報價串流中（10 秒）===")
    await asyncio.sleep(10)
    client.unsubscribe_market_data(contract)


# ════════════════════════════════════════════════════════════════════════ #
#  範例 4：即時 K 棒串流（keepUpToDate）                                      #
# ════════════════════════════════════════════════════════════════════════ #

async def example_live_bars(client: IBClient):
    fetcher = HistoricalDataFetcher(client.ib)
    contract = client.make_stock("AAPL")

    def on_bar_update(bars):
        last = bars[-1]
        print(
            f"[K棒更新] {last.date} | "
            f"O={last.open} H={last.high} L={last.low} C={last.close} | "
            f"Vol={last.volume}"
        )

    bars = fetcher.subscribe_live_bars(
        contract=contract,
        duration="1 D",
        bar_size="5m",
        on_update=on_bar_update,
    )

    print("\n=== 即時 K 棒串流中（30 秒）===")
    await asyncio.sleep(30)

    # 取消訂閱
    client.ib.cancelHistoricalData(bars)


# ════════════════════════════════════════════════════════════════════════ #
#  範例 5：多商品批次查詢                                                     #
# ════════════════════════════════════════════════════════════════════════ #

async def example_multiple(client: IBClient):
    fetcher = HistoricalDataFetcher(client.ib)
    contracts = [
        client.make_stock("AAPL"),
        client.make_stock("TSLA"),
        client.make_stock("NVDA"),
    ]

    results = await fetcher.fetch_multiple(
        contracts=contracts,
        duration="1 D",
        bar_size="15m",
    )

    for symbol, df in results.items():
        print(f"\n=== {symbol} 15m K 棒 (最後 5 筆) ===")
        print(df.tail(5).to_string())


# ════════════════════════════════════════════════════════════════════════ #
#  主程式                                                                   #
# ════════════════════════════════════════════════════════════════════════ #

async def main():
    # ── 連線設定（Paper Trading 預設 port=7497）─────────────────────────── #
    client = IBClient(
        host="127.0.0.1",
        port=7497,        # Paper: 7497 / Live: 7496 / GW Paper: 4002 / GW Live: 4001
        client_id=1,
    )

    connected = await client.connect()
    if not connected:
        log.error("無法連線，請確認 TWS / IB Gateway 已開啟並允許 API 連線")
        return

    try:
        await example_historical(client)
        await example_volume(client)
        await example_indicators(client)
        # await example_realtime(client)    # 需要開市才有即時報價
        # await example_live_bars(client)   # 需要開市
        # await example_multiple(client)
    finally:
        client.disconnect()


if __name__ == "__main__":
    asyncio.run(main())