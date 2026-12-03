"""Набор сценариев и сохранение измерений."""

import csv
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from secrets import token_urlsafe
from statistics import median

from .config import Config
from .simulation import Sample, simulate
from .xmpp import embedded_server

SCENARIOS = {
    "static": "Статический граф",
    "dynamic": "Динамический граф",
    "noise": "Только шум",
    "delay": "Только задержки",
    "loss": "Только потери",
    "all": "Все помехи",
}
MESSAGE_FIELDS = ("sent", "delivered", "lost", "pending", "discarded")
METRIC_FIELDS = ("current_mean", "error", "disagreement", *MESSAGE_FIELDS)


@dataclass(frozen=True)
class Run:
    scenario: str
    config: Config
    samples: list[Sample]

    def summary(self) -> dict:
        last = self.samples[-1]
        eps = self.config.epsilon
        return {
            "scenario": self.scenario,
            "seed": self.config.seed,
            "iterations": last.iteration,
            "epsilon": eps,
            "true_mean": last.true_mean,
            **{name: getattr(last, name) for name in METRIC_FIELDS},
            "consensus": last.disagreement <= eps,
            "average_consensus": last.disagreement <= eps and last.error <= eps,
            "first_consensus": next(
                (sample.iteration for sample in self.samples if sample.disagreement <= eps), None
            ),
            "first_average_consensus": next(
                (sample.iteration for sample in self.samples
                 if sample.disagreement <= eps and sample.error <= eps), None
            ),
        }


def scenarios(config: Config, seeds: list[int]):
    ideal = replace(config, change_every=0, noise_stddev=0, max_delay=0, loss_probability=0)
    yield "static", ideal
    yield "dynamic", replace(ideal, change_every=config.change_every)
    for seed in seeds:
        clean = replace(ideal, seed=seed)
        yield "noise", replace(clean, noise_stddev=config.noise_stddev)
        yield "delay", replace(clean, max_delay=config.max_delay)
        yield "loss", replace(clean, loss_probability=config.loss_probability)
        yield "all", replace(config, seed=seed)


async def execute(cases: list[tuple[str, Config]], port: int) -> list[Run]:
    password = token_urlsafe()
    runs = []
    async with embedded_server(port):
        for scenario, config in cases:
            runs.append(Run(scenario, config, await simulate(config, port, password)))
    return runs


def write_csv(path: Path, fields: list[str], rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        output = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        output.writeheader()
        output.writerows(rows)


def trajectory_rows(runs: list[Run]):
    for run in runs:
        for sample in run.samples:
            row = {
                "scenario": run.scenario,
                "seed": run.config.seed,
                "iteration": sample.iteration,
                "true_mean": sample.true_mean,
                **{name: getattr(sample, name) for name in METRIC_FIELDS},
            }
            row.update({f"x{index}": state for index, state in enumerate(sample.states)})
            yield row


def aggregate(rows: list[dict]):
    for scenario in dict.fromkeys(row["scenario"] for row in rows):
        cases = [row for row in rows if row["scenario"] == scenario]
        item = {
            "scenario": scenario,
            "runs": len(cases),
            "consensus_runs": sum(row["consensus"] for row in cases),
            "average_consensus_runs": sum(row["average_consensus"] for row in cases),
        }
        for metric in ("iterations", *METRIC_FIELDS):
            values = [case[metric] for case in cases]
            for label, reducer in (("min", min), ("median", median), ("max", max)):
                item[f"{metric}_{label}"] = reducer(values)
        yield item


def write_outputs(directory: Path, runs: list[Run]) -> None:
    from .plots import plot

    directory.mkdir(parents=True, exist_ok=True)
    state_fields = [f"x{index}" for index in range(len(runs[0].config.values))]
    write_csv(
        directory / "trajectories.csv",
        ["scenario", "seed", "iteration", "true_mean", *METRIC_FIELDS, *state_fields],
        trajectory_rows(runs),
    )
    summaries = [run.summary() for run in runs]
    write_csv(directory / "runs.csv", list(summaries[0]), summaries)
    totals = list(aggregate(summaries))
    write_csv(directory / "aggregate.csv", list(totals[0]), totals)
    settings = [{"scenario": run.scenario, **asdict(run.config)} for run in runs]
    (directory / "parameters.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    plot(directory, runs)
