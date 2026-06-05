"""
Rebuild option wall/OI reports from a checkpoint CSV.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from option_oi import OptionOIAnalyzer, _df_to_markdown


def rebuild_report(checkpoint: str, output_dir: str = ".") -> Path:
    checkpoint_path = Path(checkpoint)
    raw = pd.read_csv(checkpoint_path)
    raw["expiration"] = raw["expiration"].astype(str)
    for column in [
        "strike",
        "open_interest",
        "option_volume",
        "implied_vol",
        "bid",
        "ask",
        "last",
        "underlying_price",
    ]:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")

    analyzer = OptionOIAnalyzer(None)
    strike_summary = analyzer.summarize_oi(raw)
    underlying = raw.groupby(["symbol", "expiration", "strike"], as_index=False)["underlying_price"].mean()
    strike_summary = strike_summary.merge(underlying, on=["symbol", "expiration", "strike"], how="left")
    expiration_summary = analyzer.expiration_summary(raw)
    wall_by_expiration = analyzer.wall_summary_by_expiration(strike_summary)
    aggregate_wall = analyzer.aggregate_wall_summary(strike_summary)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    symbols = "_".join(sorted(raw["symbol"].dropna().astype(str).unique()))
    cutoff = str(raw["expiration"].dropna().max())
    base = f"{symbols}_{cutoff}_{stamp}"

    raw_csv = output_path / f"option_wall_oi_raw_{base}.csv"
    strike_csv = output_path / f"option_wall_oi_strikes_{base}.csv"
    wall_csv = output_path / f"option_wall_oi_walls_{base}.csv"
    expiration_csv = output_path / f"option_wall_oi_expirations_{base}.csv"
    report_path = output_path / f"option_wall_oi_{base}.md"

    raw.to_csv(raw_csv, index=False, encoding="utf-8")
    strike_summary.to_csv(strike_csv, index=False, encoding="utf-8")
    wall_by_expiration.to_csv(wall_csv, index=False, encoding="utf-8")
    expiration_summary.to_csv(expiration_csv, index=False, encoding="utf-8")

    coverage = (
        raw.groupby("symbol")
        .agg(
            expirations=("expiration", "nunique"),
            rows=("symbol", "size"),
            total_oi=("open_interest", "sum"),
            underlying_price=("underlying_price", "max"),
        )
        .reset_index()
        .sort_values("symbol")
    )

    lines = [
        "# Option Wall and OI Report",
        "",
        f"> Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"> Source checkpoint: {checkpoint_path.resolve()}",
        f"> Expiration cutoff requested: 20260930; latest expiration captured: {cutoff}.",
        "> Strike scope: +/- 25 strikes around current underlying price when the scan started.",
        "",
        "## Coverage",
        "",
        _df_to_markdown(coverage, decimals=2),
        "",
        "## Aggregate Wall Summary",
        "",
        _df_to_markdown(aggregate_wall, decimals=2),
        "",
        "## Expiration OI Summary",
        "",
        _df_to_markdown(expiration_summary, decimals=2),
        "",
        "## Wall Summary by Expiration",
        "",
        _df_to_markdown(wall_by_expiration, decimals=2),
        "",
        "## Top Total OI Strikes by Symbol",
        "",
    ]
    for symbol in sorted(strike_summary["symbol"].dropna().unique()):
        top = strike_summary[strike_summary["symbol"] == symbol].sort_values("total_oi", ascending=False).head(12)
        lines.extend([f"### {symbol}", "", _df_to_markdown(top, decimals=2), ""])

    lines.extend(
        [
            "## Notes",
            "",
            "- AMZN returned only two qualified contracts in this scan and total OI was 0, so its wall result is not reliable from this data pull.",
            "- Several farther TSLA expirations rejected 2.5-increment strikes; the report uses only qualified contracts returned by IB.",
            "- Wall calculations are based on the selected near-price strike window, not every listed strike in the full option chain.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Raw OI CSV saved: {raw_csv.resolve()}")
    print(f"Strike OI CSV saved: {strike_csv.resolve()}")
    print(f"Wall CSV saved: {wall_csv.resolve()}")
    print(f"Expiration CSV saved: {expiration_csv.resolve()}")
    print(f"Markdown report saved: {report_path.resolve()}")
    print("")
    print("Coverage")
    print(coverage.to_string(index=False))
    print("")
    print("Aggregate Walls")
    print(aggregate_wall.to_string(index=False))
    return report_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild option wall reports from checkpoint CSV.")
    parser.add_argument("checkpoint")
    parser.add_argument("--output-dir", default=".")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    rebuild_report(args.checkpoint, output_dir=args.output_dir)
