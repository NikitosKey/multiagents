"""Команды запуска протокола и серии экспериментов."""

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from loguru import logger

from .config import Config
from .experiments import execute, scenarios, write_outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "experiment"))
    parser.add_argument("--config", type=Path, default=Path("configs/lvp.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--xmpp-port", type=int, default=15222)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--verbose", action="store_true", help="показать события XMPP")
    args = parser.parse_args()
    if not 1 <= args.xmpp_port <= 65535:
        parser.error("--xmpp-port должен быть от 1 до 65535")
    if args.command == "run" and args.seeds:
        parser.error("для run используется seed из конфигурации")
    config = Config.load(args.config)

    if args.verbose:
        logging.basicConfig(level=logging.INFO)
        logger.remove()
        logger.add(sys.stderr, level="INFO")
    else:
        logger.disable("pyjabber")
    if args.command == "experiment":
        seeds = args.seeds or [config.seed + offset for offset in (0, 24, 56, 84, 120)]
        if len(set(seeds)) != len(seeds) or len(seeds) < 2 or min(seeds) < 0:
            parser.error("--seeds требует как минимум двух разных неотрицательных чисел")
        cases = list(scenarios(config, seeds))
        directory = args.output or Path("results")
    else:
        cases = [("custom", config)]
        directory = args.output or Path("runs/current")

    try:
        runs = asyncio.run(execute(cases, args.xmpp_port))
    except OSError as error:
        parser.exit(1, f"Ошибка XMPP: {error} (порт {args.xmpp_port})\n")
    write_outputs(directory, runs)
    if args.command == "run":
        print(json.dumps(runs[0].summary(), ensure_ascii=False))
    print(f"Сохранено запусков: {len(runs)}. Каталог: {directory}")


if __name__ == "__main__":
    main()
