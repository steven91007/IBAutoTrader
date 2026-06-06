from src.portfolio.health import generate_portfolio_health_report


if __name__ == "__main__":
    import argparse
    import asyncio
    import logging

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Generate portfolio health report from stock holdings.")
    parser.add_argument("symbols", nargs="*", help="Optional symbols to filter.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7497)
    parser.add_argument("--client-id", type=int, default=211)
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--db-path", default="portfolio_health.sqlite")
    parser.add_argument("--duration", default="120 D")
    parser.add_argument("--bar-size", default="1d")
    parser.add_argument("--history-timeout", type=float, default=20.0)
    args = parser.parse_args()
    asyncio.run(
        generate_portfolio_health_report(
            symbols=args.symbols or None,
            host=args.host,
            port=args.port,
            client_id=args.client_id,
            output_dir=args.output_dir,
            db_path=args.db_path,
            duration=args.duration,
            bar_size=args.bar_size,
            history_timeout=args.history_timeout,
        )
    )
