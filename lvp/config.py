"""Загрузка и проверка конфигурации эксперимента."""

import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

Topology = tuple[tuple[int, ...], ...]


def topology(agent_count: int, edges: list[list[int]]) -> Topology:
    neighbors: list[set[int]] = [set() for _ in range(agent_count)]
    for left, right in edges:
        if any(type(node) is not int or not 0 <= node < agent_count for node in (left, right)):
            raise ValueError("ребро должно связывать существующих агентов")
        if left == right or right in neighbors[left]:
            raise ValueError("петли и повторные рёбра недопустимы")
        neighbors[left].add(right)
        neighbors[right].add(left)
    return tuple(tuple(sorted(adjacency)) for adjacency in neighbors)


def validate_graph(graph: Topology, count: int) -> None:
    if len(graph) != count:
        raise ValueError("в каждом графе должно быть agent_count вершин")
    adjacency = [set(neighbors) for neighbors in graph]
    for node, neighbors in enumerate(graph):
        if (len(adjacency[node]) != len(neighbors)
            or any(type(other) is not int or not 0 <= other < count or other == node
                   or node not in adjacency[other] for other in neighbors)):
            raise ValueError("граф должен быть простым и неориентированным")

    pending = [0]
    seen = {0}
    while pending:
        for neighbor in adjacency[pending.pop()] - seen:
            seen.add(neighbor)
            pending.append(neighbor)
    if len(seen) != count:
        raise ValueError("каждый снимок топологии должен быть связным")


@dataclass(frozen=True)
class Config:
    values: tuple[float, ...]
    topologies: tuple[Topology, ...]
    change_every: int
    alpha: float
    noise_stddev: float
    max_delay: int
    loss_probability: float
    epsilon: float
    max_iterations: int
    seed: int

    @property
    def max_degree(self) -> int:
        return max(len(neighbors) for graph in self.topologies for neighbors in graph)

    def graph_at(self, iteration: int) -> Topology:
        index = iteration // self.change_every if self.change_every else 0
        return self.topologies[index % len(self.topologies)]

    def __post_init__(self) -> None:
        if not self.values or not all(isfinite(value) for value in self.values):
            raise ValueError("требуется хотя бы одно конечное начальное значение")
        if not self.topologies:
            raise ValueError("задайте начальную топологию")
        for graph in self.topologies:
            validate_graph(graph, len(self.values))
        if not isfinite(self.alpha) or not 0 < self.alpha <= 1 / (self.max_degree + 1):
            raise ValueError(f"alpha вне интервала (0, 1 / ({self.max_degree} + 1)]")
        for key in ("change_every", "max_delay", "max_iterations", "seed"):
            value = getattr(self, key)
            if type(value) is not int or value < 0:
                raise ValueError(f"{key} должен быть неотрицательным целым числом")
        if self.max_iterations == 0:
            raise ValueError("max_iterations должен быть положительным")
        if not isfinite(self.noise_stddev) or self.noise_stddev < 0:
            raise ValueError("noise_stddev должен быть конечным и неотрицательным")
        if not isfinite(self.loss_probability) or not 0 <= self.loss_probability <= 1:
            raise ValueError("loss_probability вне интервала [0, 1]")
        if not isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon должен быть конечным и положительным")

    @classmethod
    def load(cls, path: Path) -> "Config":
        data = json.loads(path.read_text(encoding="utf-8"))
        count = data.pop("agent_count")
        values = tuple(float(value) for value in data.pop("initial_values"))
        if type(count) is not int or count < 1 or len(values) != count:
            raise ValueError("задайте положительный agent_count и по одному значению на агента")
        edge_sets = [data.pop("initial_topology"), *data.pop("alternate_topologies", [])]
        return cls(values, tuple(topology(count, edges) for edges in edge_sets), **data)
