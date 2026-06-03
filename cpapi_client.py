"""
Small Interactive Brokers Client Portal Web API client.

This client talks to the local Client Portal Gateway, usually:
https://localhost:5000/v1/api

The gateway must already be running and authenticated in a browser.
"""

from __future__ import annotations

import json
import ssl
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, build_opener, HTTPSHandler

import pandas as pd


@dataclass
class CPAPIConfig:
    base_url: str = "https://localhost:5000/v1/api"
    timeout: float = 20.0
    verify_ssl: bool = False


class CPAPIError(RuntimeError):
    pass


class CPAPIClient:
    def __init__(self, config: CPAPIConfig | None = None):
        self.config = config or CPAPIConfig()
        self.base_url = self.config.base_url.rstrip("/")
        context = ssl.create_default_context()
        if not self.config.verify_ssl:
            context.check_hostname = False
            context.verify_mode = ssl.CERT_NONE
        self._opener = build_opener(HTTPSHandler(context=context))

    def request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> Any:
        query = f"?{urlencode(params, doseq=True)}" if params else ""
        url = f"{self.base_url}{path}{query}"
        data = None
        headers = {"Accept": "application/json"}
        if json_body is not None:
            data = json.dumps(json_body).encode("utf-8")
            headers["Content-Type"] = "application/json"

        req = Request(url, data=data, headers=headers, method=method.upper())
        try:
            with self._opener.open(req, timeout=self.config.timeout) as resp:
                raw = resp.read()
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise CPAPIError(f"{method} {path} failed: HTTP {exc.code}: {body}") from exc
        except URLError as exc:
            raise CPAPIError(f"{method} {path} failed: {exc.reason}") from exc

        if not raw:
            return None
        return json.loads(raw.decode("utf-8"))

    def auth_status(self) -> dict[str, Any]:
        return self.request("POST", "/iserver/auth/status", json_body={})

    def initialize_brokerage_session(self, compete: bool = True) -> dict[str, Any]:
        return self.request(
            "POST",
            "/iserver/auth/ssodh/init",
            json_body={"publish": True, "compete": compete},
        )

    def portfolio_accounts(self) -> list[dict[str, Any]]:
        data = self.request("GET", "/portfolio/accounts")
        return data if isinstance(data, list) else []

    def iserver_accounts(self) -> dict[str, Any]:
        data = self.request("GET", "/iserver/accounts")
        return data if isinstance(data, dict) else {}

    def positions(self, account_id: str, page_id: int = 0) -> list[dict[str, Any]]:
        data = self.request("GET", f"/portfolio/{account_id}/positions/{page_id}")
        return data if isinstance(data, list) else []

    def stock_positions(self, account_id: str | None = None) -> list[dict[str, Any]]:
        accounts = [{"id": account_id}] if account_id else self.portfolio_accounts()
        rows: list[dict[str, Any]] = []
        for account in accounts:
            acct_id = account.get("id") or account.get("accountId") or account.get("acctId")
            if not acct_id:
                continue
            page = 0
            while True:
                page_rows = self.positions(str(acct_id), page)
                stock_rows = [
                    row for row in page_rows
                    if row.get("assetClass") == "STK" and float(row.get("position") or 0) != 0
                ]
                rows.extend(stock_rows)
                if len(page_rows) < 100:
                    break
                page += 1
        return rows

    def search_contract(self, symbol: str, sec_type: str = "STK") -> list[dict[str, Any]]:
        data = self.request(
            "GET",
            "/iserver/secdef/search",
            params={"symbol": symbol.upper(), "secType": sec_type},
        )
        return data if isinstance(data, list) else []

    def stock_conid(self, symbol: str) -> int:
        candidates = self.search_contract(symbol, sec_type="STK")
        for item in candidates:
            if str(item.get("symbol", "")).upper() == symbol.upper():
                return int(item["conid"])
        if candidates:
            return int(candidates[0]["conid"])
        raise CPAPIError(f"No stock contract found for {symbol}")

    def option_months(self, symbol: str) -> tuple[int, list[str]]:
        candidates = self.search_contract(symbol, sec_type="STK")
        if not candidates:
            raise CPAPIError(f"No contract found for {symbol}")

        stock = candidates[0]
        conid = int(stock["conid"])
        sections = stock.get("sections") or []
        for section in sections:
            if section.get("secType") == "OPT":
                months = [m for m in str(section.get("months", "")).split(";") if m]
                return conid, months
        return conid, []

    def option_strikes(self, underlying_conid: int, month: str, exchange: str = "SMART") -> dict[str, list[float]]:
        data = self.request(
            "GET",
            "/iserver/secdef/strikes",
            params={
                "conid": underlying_conid,
                "sectype": "OPT",
                "month": month,
                "exchange": exchange,
            },
        )
        return {
            "call": [float(v) for v in data.get("call", [])],
            "put": [float(v) for v in data.get("put", [])],
        }

    def option_info(
        self,
        underlying_conid: int,
        month: str,
        strike: float,
        right: str,
        exchange: str = "SMART",
    ) -> list[dict[str, Any]]:
        data = self.request(
            "GET",
            "/iserver/secdef/info",
            params={
                "conid": underlying_conid,
                "sectype": "OPT",
                "month": month,
                "strike": strike,
                "right": right,
                "exchange": exchange,
            },
        )
        return data if isinstance(data, list) else []

    def market_snapshot(self, conids: list[int], fields: list[str | int]) -> list[dict[str, Any]]:
        if not conids:
            return []
        data = self.request(
            "GET",
            "/iserver/marketdata/snapshot",
            params={
                "conids": ",".join(str(conid) for conid in conids),
                "fields": ",".join(str(field) for field in fields),
            },
        )
        return data if isinstance(data, list) else []

    def historical_bars(
        self,
        conid: int,
        period: str = "30d",
        bar: str = "1h",
        exchange: str = "SMART",
        outside_rth: bool = False,
        source: str = "Trades",
    ) -> pd.DataFrame:
        data = self.request(
            "GET",
            "/iserver/marketdata/history",
            params={
                "conid": conid,
                "exchange": exchange,
                "period": period,
                "bar": bar,
                "outsideRth": str(outside_rth).lower(),
                "source": source,
            },
        )
        rows = []
        for bar_data in data.get("data", []):
            ts = _parse_cpapi_timestamp(bar_data.get("t"))
            volume = _num_or_none(bar_data.get("v")) or 0.0
            high = _num_or_none(bar_data.get("h"))
            low = _num_or_none(bar_data.get("l"))
            close = _num_or_none(bar_data.get("c"))
            average = close
            if high is not None and low is not None and close is not None:
                average = (high + low + close) / 3
            rows.append(
                {
                    "date": ts,
                    "open": _num_or_none(bar_data.get("o")),
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                    "barCount": None,
                    "average": average,
                }
            )
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
        return df.set_index("date", drop=False)


def _num_or_none(value) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(str(value).replace(",", "").replace("%", ""))
    except (TypeError, ValueError):
        return None


def _parse_cpapi_timestamp(value):
    numeric = _num_or_none(value)
    if numeric is None:
        return pd.NaT
    if numeric > 100_000_000_000:
        return pd.to_datetime(numeric, unit="ms", utc=True)
    if numeric > 10_000_000_000:
        return pd.to_datetime(numeric / 10, unit="s", utc=True)
    return pd.to_datetime(numeric, unit="s", utc=True)
