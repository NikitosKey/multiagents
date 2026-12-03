import argparse
import asyncio
import logging
from pathlib import Path

from loguru import logger as spade_logger

from .agents import calculate
from .experiment import run_experiments
from .graph import Graph
from .xmpp import local_xmpp


async def run(args: argparse.Namespace) -> None:
    graph = Graph.from_json(args.config) if args.command == "run" else None
    async with local_xmpp() as port:
        if graph is not None:
            result = await calculate(graph, port)
            metrics = result.metrics
            print(f"Агент {graph.root}: среднее {result.mean} (сумма {result.total}, n={result.count})")
            print(f"m={metrics.m} M={metrics.M} s={metrics.s} p={metrics.p} e={metrics.e}")
            print(
                f"Служебных: {metrics.control} (EXPLORE={metrics.explore}, REJECT={metrics.reject}); "
                f"REPORT={metrics.report}; корень получил {metrics.root_received}"
            )
        else:
            await run_experiments(port, args.output)
            print(f"Результаты записаны в {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Точное среднее на связном графе")
    parser.add_argument("--verbose", action="store_true", help="показать обмен сообщениями")
    commands = parser.add_subparsers(dest="command", required=True)
    single = commands.add_parser("run", help="запустить агентов для заданного графа")
    single.add_argument("config", type=Path)
    experiments = commands.add_parser("experiments", help="сравнить два алгоритма")
    experiments.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("average.agents").setLevel(logging.INFO if args.verbose else logging.WARNING)
    spade_logger.remove()
    try:
        asyncio.run(run(args))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
