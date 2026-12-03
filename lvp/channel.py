"""Логические такты и воздействия канала, независимые от состояний агентов."""

from collections import defaultdict
from dataclasses import dataclass
from random import Random

from .config import Config


@dataclass(frozen=True)
class Emission:
    recipient: int
    arrival: int
    noise: float


@dataclass(frozen=True)
class AgentFrame:
    tick: int
    neighbors: tuple[int, ...]
    emissions: tuple[Emission, ...]
    expected: frozenset[tuple[int, int]]


class Channel:
    def __init__(self, config: Config):
        self.config = config
        seed_source = Random(config.seed)
        self.loss_rng, self.delay_rng, self.noise_rng = (
            Random(seed_source.getrandbits(64)) for _ in range(3)
        )
        self.due: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
        self.sent = self.lost = 0

    def frames(self, tick: int) -> list[AgentFrame]:
        graph = self.config.graph_at(tick)
        outgoing: list[list[Emission]] = [[] for _ in graph]
        for sender, neighbors in enumerate(graph):
            for recipient in neighbors:
                self.sent += 1
                delay = self.delay_rng.randint(0, self.config.max_delay)
                noise = self.noise_rng.gauss(0, self.config.noise_stddev)
                if self.loss_rng.random() < self.config.loss_probability:
                    self.lost += 1
                    continue
                arrival = tick + delay
                outgoing[sender].append(Emission(recipient, arrival, noise))
                self.due[arrival, recipient].add((sender, tick))

        return [
            AgentFrame(tick, neighbors, tuple(outgoing[node]), frozenset(self.due.pop((tick, node), ())))
            for node, neighbors in enumerate(graph)
        ]
