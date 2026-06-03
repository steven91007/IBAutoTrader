"""
IB API 即時連線管理器
使用 ib_async 連接 Interactive Brokers TWS / IB Gateway
"""

import logging
from typing import Callable, Optional
from ib_async import IB, Stock, Future, Forex, Contract, Ticker
from ib_async.ib import StartupFetch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)


class IBClient:
    """
    IB 即時連線管理器

    預設連接設定:
      - TWS Paper Trading : host=127.0.0.1, port=7497
      - TWS Live          : host=127.0.0.1, port=7496
      - IB Gateway Paper  : host=127.0.0.1, port=4002
      - IB Gateway Live   : host=127.0.0.1, port=4001
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 7497,
        client_id: int = 1,
        readonly: bool = False,
        fetch_fields: StartupFetch | None = None,
    ):
        self.host = host
        self.port = port
        self.client_id = client_id
        self.readonly = readonly
        self.fetch_fields = fetch_fields
        self.ib = IB()
        self._subscribed_tickers: dict[str, Ticker] = {}

        # 連線事件 callbacks
        self.ib.connectedEvent += self._on_connected
        self.ib.disconnectedEvent += self._on_disconnected
        self.ib.errorEvent += self._on_error

    # ------------------------------------------------------------------ #
    #  連線 / 斷線                                                          #
    # ------------------------------------------------------------------ #

    async def connect(self) -> bool:
        """連接到 TWS / IB Gateway，回傳是否成功"""
        try:
            connect_kwargs = {
                "host": self.host,
                "port": self.port,
                "clientId": self.client_id,
                "readonly": self.readonly,
            }
            if self.fetch_fields is not None:
                connect_kwargs["fetchFields"] = self.fetch_fields

            await self.ib.connectAsync(**connect_kwargs)
            return self.ib.isConnected()
        except Exception as e:
            log.error(f"連線失敗: {e}")
            return False

    def disconnect(self):
        """中斷連線"""
        self.ib.disconnect()
        log.info("已中斷 IB 連線")

    def is_connected(self) -> bool:
        return self.ib.isConnected()

    # ------------------------------------------------------------------ #
    #  合約工廠                                                             #
    # ------------------------------------------------------------------ #

    @staticmethod
    def make_stock(symbol: str, exchange: str = "SMART", currency: str = "USD") -> Stock:
        return Stock(symbol, exchange, currency)

    @staticmethod
    def make_futures(symbol: str, expiry: str, exchange: str, currency: str = "USD") -> Future:
        """expiry 格式: 'YYYYMM' 或 'YYYYMMDD'"""
        return Future(symbol, expiry, exchange, currency=currency)

    @staticmethod
    def make_forex(pair: str) -> Forex:
        """pair 格式: 'EURUSD'"""
        return Forex(pair)

    # ------------------------------------------------------------------ #
    #  即時報價訂閱                                                          #
    # ------------------------------------------------------------------ #

    def subscribe_market_data(
        self,
        contract: Contract,
        on_tick: Optional[Callable[[Ticker], None]] = None,
    ) -> Ticker:
        """
        訂閱即時 Tick 資料（bid/ask/last/volume …）
        回傳 Ticker 物件；資料更新時觸發 on_tick callback。
        """
        ticker = self.ib.reqMktData(contract, "", False, False)
        key = contract.symbol

        if on_tick:
            ticker.updateEvent += lambda t: on_tick(t)

        self._subscribed_tickers[key] = ticker
        log.info(f"已訂閱即時報價: {key}")
        return ticker

    def unsubscribe_market_data(self, contract: Contract):
        """取消訂閱即時報價"""
        self.ib.cancelMktData(contract)
        self._subscribed_tickers.pop(contract.symbol, None)
        log.info(f"已取消訂閱: {contract.symbol}")

    def subscribe_realtime_bars(
        self,
        contract: Contract,
        bar_size: int = 5,
        what_to_show: str = "TRADES",
        on_bar: Optional[Callable] = None,
    ):
        """
        訂閱即時 5 秒 K 棒（bar_size 目前 IB 只支援 5 秒）
        what_to_show: 'TRADES' | 'MIDPOINT' | 'BID' | 'ASK'
        """
        bars = self.ib.reqRealTimeBars(contract, bar_size, what_to_show, False)
        if on_bar:
            bars.updateEvent += lambda bar_list: on_bar(bar_list[-1] if bar_list else None)
        log.info(f"已訂閱即時 K 棒: {contract.symbol}")
        return bars

    # ------------------------------------------------------------------ #
    #  帳戶資訊                                                             #
    # ------------------------------------------------------------------ #

    def get_account_values(self) -> list:
        return self.ib.accountValues()

    def get_portfolio(self) -> list:
        return self.ib.portfolio()

    def get_positions(self) -> list:
        return self.ib.positions()

    # ------------------------------------------------------------------ #
    #  內部事件處理                                                          #
    # ------------------------------------------------------------------ #

    def _on_connected(self):
        log.info(f"已連線到 IB ({self.host}:{self.port}) clientId={self.client_id}")

    def _on_disconnected(self):
        log.warning("IB 連線已中斷")

    def _on_error(self, req_id, error_code, error_string, contract):
        # 忽略純資訊性訊息 (2104/2106/2158 是正常狀態碼)
        if error_code in (2104, 2106, 2107, 2108, 2119, 2158):
            log.debug(f"IB 訊息 [{error_code}]: {error_string}")
        else:
            log.error(f"IB 錯誤 reqId={req_id} [{error_code}]: {error_string}")

    # ------------------------------------------------------------------ #
    #  async context manager 支援                                          #
    # ------------------------------------------------------------------ #

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, *_):
        self.disconnect()
