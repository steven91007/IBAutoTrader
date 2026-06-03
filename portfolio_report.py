"""
Portfolio 均線報告產生器
從 IB PortfolioItem 抓出所有 Stock，計算均線後輸出成 Markdown。
"""

import asyncio
import logging
from datetime import datetime
from pathlib import Path

from ib_async import Stock
from ib_client import IBClient
from historical_data import HistoricalDataFetcher
from indicators import add_all_ma

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

MA_COLS   = ["close", "sma_5", "sma_20", "sma_60", "ema_5", "ema_20", "ema_60", "vwap"]
DURATION  = "200 D"   # 足夠算出 60 期均線
BAR_SIZE  = "1 day"


# ── 工具：趨勢方向符號 ──────────────────────────────────────────────────── #

def _trend(series, n=3) -> str:
    """取最後 n 筆，判斷短期趨勢"""
    tail = series.dropna().tail(n)
    if len(tail) < 2:
        return "─"
    if tail.iloc[-1] > tail.iloc[0]:
        return "▲"
    if tail.iloc[-1] < tail.iloc[0]:
        return "▼"
    return "─"


def _fmt(val) -> str:
    if val != val:   # NaN
        return "─"
    return f"{val:.2f}"


def _price_vs_ma(close, ma) -> str:
    """close 在 MA 上方回傳 ↑，下方回傳 ↓"""
    if close != close or ma != ma:
        return ""
    return "↑" if close > ma else "↓"


# ── 單一商品報告區塊 ───────────────────────────────────────────────────── #

def _build_stock_section(symbol: str, df) -> str:
    if df.empty:
        return f"## {symbol}\n\n> 無法取得資料\n\n---\n"

    last = df.iloc[-1]
    close = last.get("close", float("nan"))

    lines = [f"## {symbol}\n"]

    # ── 最新均線數值表 ── #
    lines.append("### 最新均線數值\n")
    lines.append("| 指標 | 數值 | 價格相對位置 | 近期趨勢 |")
    lines.append("|------|-----:|:---:|:---:|")

    for col in MA_COLS:
        if col not in df.columns:
            continue
        val  = last.get(col, float("nan"))
        pos  = _price_vs_ma(close, val) if col != "close" else ""
        trd  = _trend(df[col]) if col != "close" else _trend(df["close"])
        label = {
            "close" : "收盤價",
            "sma_5" : "SMA 5",
            "sma_20": "SMA 20",
            "sma_60": "SMA 60",
            "ema_5" : "EMA 5",
            "ema_20": "EMA 20",
            "ema_60": "EMA 60",
            "vwap"  : "VWAP",
        }.get(col, col)
        lines.append(f"| {label} | {_fmt(val)} | {pos} | {trd} |")

    # ── 最近 10 筆 K 棒 ── #
    lines.append("\n### 最近 10 根 K 棒\n")
    recent = df[MA_COLS].dropna(how="all").tail(10).copy()
    # 欄位標頭
    header = "| 時間 | " + " | ".join(MA_COLS) + " |"
    sep    = "|------|" + "|".join(["---:"] * len(MA_COLS)) + "|"
    lines.append(header)
    lines.append(sep)
    for ts, row in recent.iterrows():
        ts_str = str(ts)[:19]
        vals   = " | ".join(_fmt(row.get(c, float("nan"))) for c in MA_COLS)
        lines.append(f"| {ts_str} | {vals} |")

    # ── 均線多空排列判斷 ── #
    lines.append("\n### 均線排列狀態\n")
    try:
        c   = close
        s5  = last.get("sma_5",  float("nan"))
        s20 = last.get("sma_20", float("nan"))
        s60 = last.get("sma_60", float("nan"))
        if c == c and s5 == s5 and s20 == s20 and s60 == s60:
            if c > s5 > s20 > s60:
                lines.append("> **多頭排列** ✅　Price > SMA5 > SMA20 > SMA60")
            elif c < s5 < s20 < s60:
                lines.append("> **空頭排列** ❌　Price < SMA5 < SMA20 < SMA60")
            else:
                lines.append("> **盤整 / 混合排列** ⚠️")
    except Exception:
        pass

    lines.append("\n---\n")
    return "\n".join(lines)


# ── 主流程 ─────────────────────────────────────────────────────────────── #

async def generate_report(
    host: str = "127.0.0.1",
    port: int = 7497,
    client_id: int = 2,
    output_dir: str = ".",
):
    client = IBClient(host=host, port=port, client_id=client_id)
    connected = await client.connect()
    if not connected:
        log.error("無法連線，請確認 TWS / IB Gateway 已開啟")
        return

    try:
        # 1. 取得 Portfolio，篩出 STK
        await asyncio.sleep(1)               # 等帳戶資料載入
        portfolio = client.get_portfolio()
        stocks = [
            item for item in portfolio
            if item.contract.secType == "STK"
        ]

        if not stocks:
            log.warning("Portfolio 中沒有 STK 部位")
            return

        log.info(f"找到 {len(stocks)} 檔股票: {[s.contract.symbol for s in stocks]}")

        # 2. 逐一查詢歷史資料並計算均線
        fetcher  = HistoricalDataFetcher(client.ib)
        sections = []

        for item in stocks:
            symbol   = item.contract.symbol
            exchange = item.contract.primaryExchange or item.contract.exchange or "SMART"
            currency = item.contract.currency or "USD"
            contract = Stock(symbol, "SMART", currency)

            log.info(f"查詢 {symbol} ...")
            df = await fetcher.fetch_bars(
                contract=contract,
                duration=DURATION,
                bar_size=BAR_SIZE,
                use_rth=True,
            )

            if not df.empty:
                df = add_all_ma(
                    df,
                    sma_periods=[5, 20, 60],
                    ema_periods=[5, 20, 60],
                    vwap=True,
                )

            sections.append(_build_stock_section(symbol, df))
            await asyncio.sleep(0.5)    # 避免 IB pacing 限制

        # 3. 組合 Markdown
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        md  = [
            f"# Portfolio 均線報告",
            f"",
            f"> 產生時間：{now}　|　資料週期：{BAR_SIZE}　|　回溯：{DURATION}",
            f"",
            f"## 持倉概覽",
            f"",
            "| 代號 | 部位 | 平均成本 | 市值 | 未實現損益 |",
            "|------|-----:|--------:|-----:|-----------:|",
        ]
        for item in stocks:
            sym  = item.contract.symbol
            pos  = item.position
            cost = _fmt(item.averageCost)
            mval = _fmt(item.marketValue)
            pnl  = _fmt(item.unrealizedPNL)
            md.append(f"| {sym} | {pos:,.0f} | {cost} | {mval} | {pnl} |")

        md.append("")
        md.append("---")
        md.append("")
        md.extend(sections)

        # 4. 寫入檔案
        output_path = Path(output_dir) / f"portfolio_ma_{datetime.now().strftime('%Y%m%d_%H%M')}.md"
        output_path.write_text("\n".join(md), encoding="utf-8")
        log.info(f"報告已儲存：{output_path.resolve()}")
        print(f"\n報告路徑：{output_path.resolve()}")

    finally:
        client.disconnect()


if __name__ == "__main__":
    asyncio.run(generate_report(
        host="127.0.0.1",
        port=7497,       # Paper: 7497 / Live: 7496
        client_id=2,
        output_dir=".",
    ))