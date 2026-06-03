"""
Technical indicators and volume-profile helpers.
"""

import numpy as np
import pandas as pd


def add_sma(df: pd.DataFrame, periods: list[int] = (5, 10, 20, 60, 120, 240)) -> pd.DataFrame:
    """Add simple moving averages in-place and return the DataFrame."""
    for period in periods:
        df[f"sma_{period}"] = df["close"].rolling(window=period).mean()
    return df


def add_ema(df: pd.DataFrame, periods: list[int] = (5, 10, 20, 60, 120, 240)) -> pd.DataFrame:
    """Add exponential moving averages in-place and return the DataFrame."""
    for period in periods:
        df[f"ema_{period}"] = df["close"].ewm(span=period, adjust=False).mean()
    return df


def add_vwap(df: pd.DataFrame, session_reset: bool = True) -> pd.DataFrame:
    """
    Add VWAP using IB's `average` column when available.

    When `session_reset` is true, VWAP resets each trading day.
    """
    if "volume" not in df.columns or "average" not in df.columns:
        raise ValueError("DataFrame requires `volume` and `average` for VWAP")

    typical = df["average"]
    if session_reset and df.index.tz is not None:
        date_key = df.index.normalize()
        df["vwap"] = (
            (typical * df["volume"]).groupby(date_key).cumsum()
            / df["volume"].groupby(date_key).cumsum()
        )
    else:
        cum_vol = df["volume"].cumsum()
        cum_tp = (typical * df["volume"]).cumsum()
        df["vwap"] = cum_tp / cum_vol

    return df


def add_all_ma(
    df: pd.DataFrame,
    sma_periods: list[int] = (5, 20, 60),
    ema_periods: list[int] = (5, 20, 60),
    vwap: bool = True,
) -> pd.DataFrame:
    """Add SMA, EMA, and optionally VWAP."""
    df = add_sma(df, sma_periods)
    df = add_ema(df, ema_periods)
    if vwap:
        try:
            df = add_vwap(df)
        except ValueError:
            pass
    return df


class VolumeProfile:
    """
    Compute a simple volume profile from OHLCV bars.

    The profile is built from price bins spanning the input high/low range.
    Each bar's volume is distributed across the bins overlapped by its
    high-low range, which is more appropriate for daily bars than assigning
    the full bar volume to one single price.
    """

    def __init__(self, df: pd.DataFrame, bins: int = 100, value_area_pct: float = 0.70):
        if df.empty:
            raise ValueError("DataFrame is empty")

        self.df = df.copy()
        self.bins = bins
        self.value_area_pct = value_area_pct

        self.profile: pd.DataFrame = pd.DataFrame()
        self.poc: float = 0.0
        self.vah: float = 0.0
        self.val: float = 0.0
        self.va_volume: float = 0.0

        self._compute()

    def _compute(self) -> None:
        df = self.df

        price_min = df["low"].min()
        price_max = df["high"].max()
        if pd.isna(price_min) or pd.isna(price_max):
            raise ValueError("DataFrame requires `low` and `high` columns")
        if np.isclose(price_min, price_max):
            price_max = price_min + 1e-6

        bin_edges = np.linspace(price_min, price_max, self.bins + 1)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        price_col = "average" if "average" in df.columns else "close"
        volumes = np.zeros(self.bins, dtype=float)

        for _, row in df.iterrows():
            vol = row["volume"] if not np.isnan(row["volume"]) else 0
            if vol <= 0:
                continue

            low = row["low"] if not np.isnan(row["low"]) else np.nan
            high = row["high"] if not np.isnan(row["high"]) else np.nan
            price = row[price_col] if not np.isnan(row[price_col]) else row.get("close")

            if np.isnan(low) or np.isnan(high):
                self._add_single_price_volume(volumes, bin_edges, price, vol)
                continue

            if high < low:
                low, high = high, low

            if np.isclose(high, low):
                self._add_single_price_volume(volumes, bin_edges, price, vol)
                continue

            overlap_start = np.maximum(bin_edges[:-1], low)
            overlap_end = np.minimum(bin_edges[1:], high)
            overlaps = np.maximum(overlap_end - overlap_start, 0)
            overlap_total = overlaps.sum()

            if overlap_total <= 0:
                self._add_single_price_volume(volumes, bin_edges, price, vol)
                continue

            volumes += vol * (overlaps / overlap_total)

        total_vol = volumes.sum()
        profile = pd.DataFrame(
            {
                "price_level": bin_centers,
                "volume": volumes,
                "cumulative_pct": np.cumsum(volumes) / total_vol * 100 if total_vol > 0 else 0,
            }
        ).sort_values("price_level").reset_index(drop=True)

        poc_idx = profile["volume"].idxmax()
        self.poc = float(profile.loc[poc_idx, "price_level"])

        target_vol = total_vol * self.value_area_pct
        self.va_volume, self.vah, self.val = self._calc_value_area(profile, poc_idx, target_vol)
        self.profile = profile

    @staticmethod
    def _add_single_price_volume(
        volumes: np.ndarray,
        bin_edges: np.ndarray,
        price: float,
        volume: float,
    ) -> None:
        idx = np.searchsorted(bin_edges[1:], price, side="left")
        idx = max(0, min(idx, len(volumes) - 1))
        volumes[idx] += volume

    @staticmethod
    def _calc_value_area(
        profile: pd.DataFrame,
        poc_idx: int,
        target_vol: float,
    ) -> tuple[float, float, float]:
        accumulated = profile.loc[poc_idx, "volume"]
        hi_idx = poc_idx
        lo_idx = poc_idx
        n = len(profile)

        while accumulated < target_vol:
            can_go_up = hi_idx + 1 < n
            can_go_down = lo_idx - 1 >= 0

            if not can_go_up and not can_go_down:
                break

            vol_up = profile.loc[hi_idx + 1, "volume"] if can_go_up else -1
            vol_down = profile.loc[lo_idx - 1, "volume"] if can_go_down else -1

            if vol_up >= vol_down:
                hi_idx += 1
                accumulated += vol_up
            else:
                lo_idx -= 1
                accumulated += vol_down

        vah = float(profile.loc[hi_idx, "price_level"])
        val = float(profile.loc[lo_idx, "price_level"])
        return accumulated, vah, val

    def summary(self) -> dict:
        return {
            "POC": round(self.poc, 4),
            "VAH": round(self.vah, 4),
            "VAL": round(self.val, 4),
            "VA_volume": self.va_volume,
            "total_volume": self.profile["volume"].sum(),
        }

    def top_levels(self, n: int = 10) -> pd.DataFrame:
        """Return the top-N price levels by assigned volume."""
        return self.profile.nlargest(n, "volume").reset_index(drop=True)

    def print_summary(self) -> None:
        summary = self.summary()
        print("\n=== Volume Profile ===")
        print(f"  POC (Point of Control) : {summary['POC']}")
        print(f"  VAH (Value Area High)  : {summary['VAH']}")
        print(f"  VAL (Value Area Low)   : {summary['VAL']}")
        print(f"  Value Area Volume      : {summary['VA_volume']:,.0f}")
        print(f"  Total Volume           : {summary['total_volume']:,.0f}")
        print("\n  Top 10 Price Levels:")
        print(self.top_levels(10).to_string(index=False))
