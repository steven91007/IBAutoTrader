from __future__ import annotations

import asyncio
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd
from ib_async import Stock

from historical_data import HistoricalDataFetcher
from ib_client import IBClient
from indicators import add_sma
from option_oi import _df_to_markdown

log = logging.getLogger(__name__)

DEFAULT_DB_PATH = "portfolio_health.sqlite"
DEFAULT_DURATION = "120 D"
DEFAULT_BAR_SIZE = "1d"
MA_PERIODS = [5, 10, 20, 60]


@dataclass
class HoldingSnapshot:
    symbol: str
    position: float
    average_cost: float | None
    market_value: float | None
    unrealized_pnl: float | None
    currency: str


class PortfolioHealthTracker:
    def __init__(self, **kwargs):
        self.symbols = kwargs.pop("symbols", None)
        self.client = IBClient(
            host=kwargs.get("host", "127.0.0.1"),
            port=kwargs.get("port", 7497),
            client_id=kwargs.get("client_id", 211),
        )
        self.output_dir = Path(kwargs.get("output_dir", "."))
        self.db_path = Path(kwargs.get("db_path", DEFAULT_DB_PATH))
        self.duration = kwargs.get("duration", DEFAULT_DURATION)
        self.bar_size = kwargs.get("bar_size", DEFAULT_BAR_SIZE)
        self.history_timeout = kwargs.get("history_timeout", 20.0)
        self.stop_loss_ma_period = int(kwargs.get("stop_loss_ma_period", 5))
        self.stop_loss_buffer_pct = float(kwargs.get("stop_loss_buffer_pct", 1.5))

    @staticmethod
    def _num(value) -> float | None:
        try:
            return None if value is None or pd.isna(value) else float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _pct(part, whole):
        return None if part is None or whole in (None, 0) else part / whole * 100

    @classmethod
    def _trend_alignment(cls, row: pd.Series) -> tuple[int, str]:
        close = cls._num(row.get("close"))
        sma_5 = cls._num(row.get("sma_5"))
        sma_10 = cls._num(row.get("sma_10"))
        sma_20 = cls._num(row.get("sma_20"))
        sma_60 = cls._num(row.get("sma_60"))
        if any(v is None for v in [close, sma_5, sma_10, sma_20, sma_60]):
            return 0, "INSUFFICIENT"
        if close > sma_5 > sma_10 > sma_20 > sma_60:
            return 25, "BULL_STACK"
        if close > sma_20 and sma_5 > sma_20:
            return 18, "CONSTRUCTIVE"
        if close < sma_5 < sma_10 < sma_20 < sma_60:
            return 0, "BEAR_STACK"
        if close < sma_20:
            return 6, "BELOW_20MA"
        return 12, "MIXED"

    @staticmethod
    def _ma_distance_points(distance_pct, *, short_term):
        if distance_pct is None:
            return 0
        if short_term:
            if distance_pct >= 0:
                return 12
            if distance_pct >= -2:
                return 9
            if distance_pct >= -5:
                return 5
            return 0
        if distance_pct >= 3:
            return 16
        if distance_pct >= 0:
            return 14
        if distance_pct >= -3:
            return 9
        if distance_pct >= -8:
            return 4
        return 0

    @staticmethod
    def _drawdown_points(drawdown_pct):
        if drawdown_pct is None:
            return 5
        if drawdown_pct >= -5:
            return 15
        if drawdown_pct >= -10:
            return 10
        if drawdown_pct >= -18:
            return 5
        return 0

    @staticmethod
    def _pnl_points(unrealized_pnl_pct):
        if unrealized_pnl_pct is None:
            return 5
        if unrealized_pnl_pct >= 20:
            return 15
        if unrealized_pnl_pct >= 0:
            return 12
        if unrealized_pnl_pct >= -8:
            return 7
        if unrealized_pnl_pct >= -15:
            return 3
        return 0

    def _stop_loss_metrics(self, last, close):
        ma = self._num(last.get(f"sma_{self.stop_loss_ma_period}"))
        if ma is None:
            return {
                "stop_loss_ma_period": self.stop_loss_ma_period,
                "stop_loss_buffer_pct": self.stop_loss_buffer_pct,
                "stop_loss_ma": None,
                "stop_loss_price": None,
                "stop_loss_distance_pct": None,
                "stop_loss_triggered": None,
                "stop_loss_note": "No moving-average stop loss available.",
            }

        stop_loss_price = ma * (1 - self.stop_loss_buffer_pct / 100)
        distance_pct = self._pct((close - stop_loss_price) if close is not None else None, close)
        triggered = None if close is None else close <= stop_loss_price
        note = (
            f"Close is below the {self.stop_loss_ma_period}MA stop line."
            if triggered
            else f"Stop line is {self.stop_loss_buffer_pct:.2f}% below the {self.stop_loss_ma_period}MA."
        )
        return {
            "stop_loss_ma_period": self.stop_loss_ma_period,
            "stop_loss_buffer_pct": self.stop_loss_buffer_pct,
            "stop_loss_ma": ma,
            "stop_loss_price": stop_loss_price,
            "stop_loss_distance_pct": distance_pct,
            "stop_loss_triggered": triggered,
            "stop_loss_note": note,
        }

    @classmethod
    def _compute_health(cls, symbol, holding, bars, snapshot_at, *, stop_loss_ma_period: int, stop_loss_buffer_pct: float):
        if bars.empty:
            return {
                "snapshot_date": snapshot_at.strftime("%Y-%m-%d"),
                "snapshot_timestamp": snapshot_at.strftime("%Y-%m-%d %H:%M:%S"),
                "symbol": symbol,
                "position": holding.position,
                "average_cost": holding.average_cost,
                "market_value": holding.market_value,
                "unrealized_pnl": holding.unrealized_pnl,
                "last_close": None,
                "sma_5": None,
                "sma_10": None,
                "sma_20": None,
                "sma_60": None,
                "dist_sma_5_pct": None,
                "dist_sma_10_pct": None,
                "dist_sma_20_pct": None,
                "dist_sma_60_pct": None,
                "drawdown_20d_pct": None,
                "unrealized_pnl_pct": None,
                "stop_loss_ma_period": stop_loss_ma_period,
                "stop_loss_buffer_pct": stop_loss_buffer_pct,
                "stop_loss_ma": None,
                "stop_loss_price": None,
                "stop_loss_distance_pct": None,
                "stop_loss_triggered": None,
                "stop_loss_note": "No historical bars returned.",
                "health_score": 0,
                "risk_score": 100,
                "health_label": "NO_DATA",
                "risk_label": "CRITICAL",
                "trend_label": "NO_DATA",
                "notes": "No historical bars returned.",
            }

        data = add_sma(bars.copy(), periods=MA_PERIODS)
        last = data.iloc[-1]
        close = cls._num(last.get("close"))
        high_20 = cls._num(data["high"].tail(20).max()) if "high" in data else None
        drawdown_pct = cls._pct((close - high_20) if close is not None and high_20 is not None else None, high_20)
        position_cost = abs(holding.average_cost * holding.position) if holding.average_cost is not None and holding.position is not None else None
        unrealized_pnl_pct = cls._pct(holding.unrealized_pnl, position_cost)

        distances = {}
        for period in MA_PERIODS:
            ma = cls._num(last.get(f"sma_{period}"))
            distances[f"dist_sma_{period}_pct"] = cls._pct((close - ma) if close is not None and ma is not None else None, ma)

        trend_points, trend_label = cls._trend_alignment(last)
        stop_loss = cls(stop_loss_ma_period=stop_loss_ma_period, stop_loss_buffer_pct=stop_loss_buffer_pct)._stop_loss_metrics(last, close)
        health_score = (
            trend_points
            + cls._ma_distance_points(distances["dist_sma_5_pct"], short_term=True)
            + cls._ma_distance_points(distances["dist_sma_10_pct"], short_term=True)
            + cls._ma_distance_points(distances["dist_sma_20_pct"], short_term=False)
            + cls._ma_distance_points(distances["dist_sma_60_pct"], short_term=False)
            + cls._drawdown_points(drawdown_pct)
            + cls._pnl_points(unrealized_pnl_pct)
        )
        health_score = max(0, min(100, float(health_score)))

        notes = []
        if distances["dist_sma_20_pct"] is not None and distances["dist_sma_20_pct"] < -3:
            notes.append("Price is meaningfully below 20MA.")
        if distances["dist_sma_60_pct"] is not None and distances["dist_sma_60_pct"] < -5:
            notes.append("Price is weak versus 60MA.")
        if drawdown_pct is not None and drawdown_pct < -10:
            notes.append("20-day drawdown is elevated.")
        if unrealized_pnl_pct is not None and unrealized_pnl_pct < -8:
            notes.append("Position P/L is below risk threshold.")
        if stop_loss["stop_loss_triggered"] is True:
            notes.append("Price has crossed below the relative stop line.")
        if not notes:
            notes.append("No major health warning.")

        result = {
            "snapshot_date": snapshot_at.strftime("%Y-%m-%d"),
            "snapshot_timestamp": snapshot_at.strftime("%Y-%m-%d %H:%M:%S"),
            "symbol": symbol,
            "position": holding.position,
            "average_cost": holding.average_cost,
            "market_value": holding.market_value,
            "unrealized_pnl": holding.unrealized_pnl,
            "last_close": close,
            "sma_5": cls._num(last.get("sma_5")),
            "sma_10": cls._num(last.get("sma_10")),
            "sma_20": cls._num(last.get("sma_20")),
            "sma_60": cls._num(last.get("sma_60")),
            "drawdown_20d_pct": drawdown_pct,
            "unrealized_pnl_pct": unrealized_pnl_pct,
            "stop_loss_ma_period": stop_loss["stop_loss_ma_period"],
            "stop_loss_buffer_pct": stop_loss["stop_loss_buffer_pct"],
            "stop_loss_ma": stop_loss["stop_loss_ma"],
            "stop_loss_price": stop_loss["stop_loss_price"],
            "stop_loss_distance_pct": stop_loss["stop_loss_distance_pct"],
            "stop_loss_triggered": stop_loss["stop_loss_triggered"],
            "stop_loss_note": stop_loss["stop_loss_note"],
            "health_score": health_score,
            "risk_score": 100 - health_score,
            "health_label": "HEALTHY" if health_score >= 75 else "WATCH" if health_score >= 55 else "RISKY" if health_score >= 35 else "EXIT_REVIEW",
            "risk_label": "LOW" if health_score >= 75 else "MEDIUM" if health_score >= 55 else "HIGH" if health_score >= 35 else "CRITICAL",
            "trend_label": trend_label,
            "notes": " ".join(notes),
        }
        result.update(distances)
        return result

    @staticmethod
    def _portfolio_stock_holdings(portfolio_items):
        holdings = []
        for item in portfolio_items:
            contract = item.contract
            if getattr(contract, "secType", None) != "STK":
                continue
            position = PortfolioHealthTracker._num(getattr(item, "position", None))
            if position in (None, 0):
                continue
            holdings.append(
                HoldingSnapshot(
                    contract.symbol,
                    position,
                    PortfolioHealthTracker._num(getattr(item, "averageCost", None)),
                    PortfolioHealthTracker._num(getattr(item, "marketValue", None)),
                    PortfolioHealthTracker._num(getattr(item, "unrealizedPNL", None)),
                    getattr(contract, "currency", "USD") or "USD",
                )
            )
        return holdings

    @staticmethod
    def _connect_db(path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS portfolio_health_snapshots (
                snapshot_date TEXT NOT NULL,
                snapshot_timestamp TEXT NOT NULL,
                symbol TEXT NOT NULL,
                position REAL,
                average_cost REAL,
                market_value REAL,
                unrealized_pnl REAL,
                last_close REAL,
                sma_5 REAL,
                sma_10 REAL,
                sma_20 REAL,
                sma_60 REAL,
                dist_sma_5_pct REAL,
                dist_sma_10_pct REAL,
                dist_sma_20_pct REAL,
                dist_sma_60_pct REAL,
                drawdown_20d_pct REAL,
                unrealized_pnl_pct REAL,
                stop_loss_ma_period INTEGER,
                stop_loss_buffer_pct REAL,
                stop_loss_ma REAL,
                stop_loss_price REAL,
                stop_loss_distance_pct REAL,
                stop_loss_triggered INTEGER,
                stop_loss_note TEXT,
                health_score REAL,
                risk_score REAL,
                health_label TEXT,
                risk_label TEXT,
                trend_label TEXT,
                notes TEXT,
                PRIMARY KEY (snapshot_date, symbol)
            )
            """
        )
        conn.commit()
        return conn

    @staticmethod
    def _save_to_db(conn, frame):
        if frame.empty:
            return
        columns = list(frame.columns)
        placeholders = ", ".join(["?"] * len(columns))
        update_cols = [c for c in columns if c not in ("snapshot_date", "symbol")]
        sql = (
            f"INSERT INTO portfolio_health_snapshots ({', '.join(columns)}) "
            f"VALUES ({placeholders}) "
            f"ON CONFLICT(snapshot_date, symbol) DO UPDATE SET "
            + ", ".join(f"{c}=excluded.{c}" for c in update_cols)
        )
        rows = [tuple(None if pd.isna(value) else int(value) if isinstance(value, bool) else value for value in row) for row in frame.itertuples(index=False, name=None)]
        conn.executemany(sql, rows)
        conn.commit()

    def _build_markdown(self, frame, db_path, snapshot_at):
        if frame.empty:
            return "# Portfolio Health Report\n\n_No data_\n"
        summary_cols = [
            "symbol",
            "health_score",
            "risk_score",
            "health_label",
            "risk_label",
            "trend_label",
            "last_close",
            "dist_sma_5_pct",
            "dist_sma_10_pct",
            "dist_sma_20_pct",
            "dist_sma_60_pct",
            "drawdown_20d_pct",
            "unrealized_pnl_pct",
            "stop_loss_ma_period",
            "stop_loss_buffer_pct",
            "stop_loss_price",
            "stop_loss_distance_pct",
            "stop_loss_triggered",
            "notes",
            "stop_loss_note",
        ]
        summary = frame[summary_cols].sort_values(["risk_score", "symbol"], ascending=[False, True])
        risky = summary[summary["risk_score"] >= 45]
        return "\n".join(
            [
                "# Portfolio Health Report",
                "",
                f"> Generated: {snapshot_at.strftime('%Y-%m-%d %H:%M:%S')}",
                f"> SQLite DB: {db_path.resolve()}",
                "> Score: health_score higher is better; risk_score = 100 - health_score.",
                f"> Relative stop rule: {self.stop_loss_ma_period}MA with {self.stop_loss_buffer_pct:.2f}% buffer.",
                "",
                "## Highest Risk",
                "",
                _df_to_markdown(risky, decimals=2, max_rows=20),
                "",
                "## Relative Stop Loss",
                "",
                _df_to_markdown(
                    summary[
                        [
                            "symbol",
                            "stop_loss_ma_period",
                            "stop_loss_buffer_pct",
                            "stop_loss_price",
                            "stop_loss_distance_pct",
                            "stop_loss_triggered",
                            "stop_loss_note",
                        ]
                    ],
                    decimals=2,
                ),
                "",
                "## Full Health Table",
                "",
                _df_to_markdown(summary, decimals=2),
                "",
            ]
        )

    async def run(self):
        connected = await self.client.connect()
        if not connected:
            log.error("Failed to connect to TWS / IB Gateway.")
            return None
        snapshot_at = datetime.now()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        db_file = self.db_path if self.db_path.is_absolute() else self.output_dir / self.db_path
        try:
            await asyncio.sleep(1)
            holdings = self._portfolio_stock_holdings(self.client.get_portfolio())
            if self.symbols:
                wanted = {s.upper() for s in self.symbols}
                holdings = [h for h in holdings if h.symbol.upper() in wanted]
            if not holdings:
                log.warning("No stock holdings found.")
                return None
            fetcher = HistoricalDataFetcher(self.client.ib)
            rows = []
            for holding in holdings:
                contract = Stock(holding.symbol, "SMART", holding.currency)
                try:
                    bars = await asyncio.wait_for(
                        fetcher.fetch_bars(
                            contract=contract,
                            duration=self.duration,
                            bar_size=self.bar_size,
                            what_to_show="trades",
                            use_rth=True,
                            timeout=self.history_timeout,
                        ),
                        timeout=self.history_timeout + 5,
                    )
                except Exception as exc:
                    log.warning("Historical data failed for %s: %s", holding.symbol, exc)
                    bars = pd.DataFrame()
                rows.append(
                    self._compute_health(
                        holding.symbol,
                        holding,
                        bars,
                        snapshot_at,
                        stop_loss_ma_period=self.stop_loss_ma_period,
                        stop_loss_buffer_pct=self.stop_loss_buffer_pct,
                    )
                )
                await asyncio.sleep(0.4)
            frame = pd.DataFrame(rows)
            with self._connect_db(db_file) as conn:
                self._save_to_db(conn, frame)
            report_path = self.output_dir / f"portfolio_health_{snapshot_at.strftime('%Y%m%d_%H%M')}.md"
            report_path.write_text(self._build_markdown(frame, db_file, snapshot_at), encoding="utf-8")
            csv_path = self.output_dir / f"portfolio_health_{snapshot_at.strftime('%Y%m%d_%H%M')}.csv"
            frame.to_csv(csv_path, index=False, encoding="utf-8")
            print(f"Portfolio health report saved: {report_path.resolve()}")
            print(f"Portfolio health CSV saved: {csv_path.resolve()}")
            print(f"Portfolio health SQLite saved: {db_file.resolve()}")
            return report_path
        finally:
            self.client.disconnect()


async def generate_portfolio_health_report(**kwargs):
    return await PortfolioHealthTracker(**kwargs).run()
