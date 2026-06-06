from src.portfolio.report import generate_report


if __name__ == "__main__":
    import asyncio
    import logging

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    asyncio.run(generate_report(host="127.0.0.1", port=7497, client_id=2, output_dir="."))
