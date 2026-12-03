import csv
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

from .agents import Metrics, Result, calculate
from .graph import Graph


def control_average(graph: Graph) -> Result:
    """Idealized direct delivery of one value per peer to a central collector."""
    total = graph.values[graph.root]
    arrivals = 0
    for node, value in graph.values.items():
        if node != graph.root:
            # One application message carrying the value straight to the collector.
            total += value
            arrivals += 1
    count = len(graph.values)
    return Result(
        total / count,
        total,
        count,
        Metrics(m=0, M=arrivals, s=arrivals, p=1, e=3 * arrivals + 3, root_received=arrivals),
    )


def experiment_graphs() -> dict[str, Graph]:
    values = {"a": -7, "b": "0.125", "c": "3/7", "d": "3.5", "e": "0.125"}
    chain = [list(edge) for edge in zip("abcd", "bcde")]
    edges = {
        "chain": chain,
        "star": [["a", leaf] for leaf in "bcde"],
        "ring": [*chain, ["e", "a"]],
        "complete": [list(edge) for edge in combinations(values, 2)],
        "arbitrary": [*chain, ["a", "e"], ["b", "d"], ["b", "e"]],
    }
    graphs = {
        name: Graph.from_config({"root": "a", "values": values, "edges": links})
        for name, links in edges.items()
    }
    graphs["single"] = Graph.from_config({"root": "a", "values": {"a": "3/7"}, "edges": []})
    return graphs


async def run_experiments(port: int, output: Path) -> None:
    rows = []
    for case, graph in experiment_graphs().items():
        distributed = await calculate(graph, port)
        control = control_average(graph)
        if (distributed.total, distributed.count, distributed.mean) != (
            control.total, control.count, control.mean
        ):
            raise RuntimeError(f"{case}: distributed and control results differ")
        for method, result in [("distributed", distributed), ("central", control)]:
            rows.append({
                "graph": case,
                "method": method,
                "nodes": result.count,
                "edges": sum(map(len, graph.neighbors.values())) // 2,
                "root": graph.root,
                "mean": str(result.mean),
                "sum": str(result.total),
                **asdict(result.metrics),
                "control_messages": result.metrics.control,
            })

    output.mkdir(parents=True, exist_ok=True)
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    save_plot(rows, output / "comparison.png")


def save_plot(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    labels = {
        "chain": "Цепочка",
        "star": "Звезда",
        "ring": "Кольцо",
        "complete": "Полный",
        "arbitrary": "Произвольный",
        "single": "Один узел",
    }
    titles = {
        "m": "m · сообщения между агентами",
        "M": "M · сообщения в центр",
        "s": "s · сложения и вычитания",
        "p": "p · деления",
        "e": "e · ячейки памяти",
    }
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), layout="constrained")
    fig.suptitle("Точное усреднение на связных графах", fontsize=16)
    distributed = [row for row in rows if row["method"] == "distributed"]
    central = [row for row in rows if row["method"] == "central"]
    positions = range(len(distributed))
    width = 0.34
    for (metric, title), axis in zip(titles.items(), axes.flat):
        first = axis.bar(
            [x - width / 2 for x in positions],
            [row[metric] for row in distributed],
            width,
            label="Остовное дерево",
            color="#24649a",
        )
        second = axis.bar(
            [x + width / 2 for x in positions],
            [row[metric] for row in central],
            width,
            label="Прямой сбор",
            color="#a85319",
        )
        axis.bar_label(first, padding=2, fontsize=8)
        axis.bar_label(second, padding=2, fontsize=8)
        axis.margins(y=0.16)
        axis.set_title(title, loc="left")
        axis.set_xticks(
            positions,
            [labels[row["graph"]] for row in distributed],
            rotation=18,
            ha="right",
        )
        axis.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=2))
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(handles=[first, second], loc="center", frameon=False)
    fig.savefig(path, dpi=140)
    plt.close(fig)
