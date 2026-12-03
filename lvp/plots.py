"""Графики траекторий и ошибок."""

from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .experiments import SCENARIOS, Run


def plot(directory: Path, runs: list[Run]) -> None:
    scenarios = [item for item in (*SCENARIOS, "custom") if any(run.scenario == item for run in runs)]
    columns = min(3, len(scenarios))
    rows = (len(scenarios) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, squeeze=False, figsize=(4.5 * columns, 3.2 * rows))
    for scenario, axis in zip(scenarios, axes.flat):
        run = next(run for run in runs if run.scenario == scenario)
        ticks = [sample.iteration for sample in run.samples]
        for agent, states in enumerate(zip(*(sample.states for sample in run.samples))):
            axis.plot(ticks, states, label=str(agent), linewidth=1.2)
        axis.axhline(run.samples[0].true_mean, color="black", linestyle="--", label="Среднее")
        axis.set(title=f"{SCENARIOS.get(scenario, 'Сценарий')} (seed={run.config.seed})",
                 xlabel="Итерация", ylabel="Состояние")
        axis.grid(alpha=0.2)
    for axis in list(axes.flat)[len(scenarios):]:
        axis.set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if len(labels) <= 11:
        figure.legend(handles, labels, loc="lower center", ncols=min(len(labels), 8), fontsize=9)
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    figure.savefig(directory / "states.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for metric, title, axis in zip(
        ("error", "disagreement"), ("Максимальная ошибка к среднему", "Рассогласование"), axes
    ):
        for scenario in scenarios:
            batch = [run for run in runs if run.scenario == scenario]
            ticks = [sample.iteration for sample in batch[0].samples]
            series = list(zip(*([getattr(sample, metric) for sample in run.samples] for run in batch)))
            line, = axis.plot(ticks, [median(values) for values in series],
                              label=SCENARIOS.get(scenario, "Сценарий"))
            if len(batch) > 1:
                axis.fill_between(ticks, [min(values) for values in series],
                                  [max(values) for values in series], color=line.get_color(), alpha=0.10)
        epsilon = runs[0].config.epsilon
        axis.axhline(epsilon, color="black", linestyle="--", linewidth=1, label="ε")
        axis.set_yscale("symlog", linthresh=min(1e-12, epsilon / 10))
        axis.set_ylim(bottom=0)
        axis.set(title=title, xlabel="Итерация", ylabel="Отклонение")
        axis.grid(alpha=0.2)
    handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncols=min(4, len(labels)), fontsize=8)
    figure.tight_layout(rect=(0, 0.1, 1, 1))
    figure.savefig(directory / "metrics.png", dpi=150)
    plt.close(figure)
