"""Локальное состояние агента и наблюдения его соседей."""

from collections import defaultdict
from dataclasses import dataclass, field
from math import fsum, isfinite

from .channel import AgentFrame


@dataclass(frozen=True)
class Observation:
    sender: int
    sent_at: int
    value: float


@dataclass
class VotingAgent:
    identifier: int
    state: float
    alpha: float
    last_seen: dict[int, int] = field(default_factory=dict)
    outbox: dict[int, list[tuple[int, Observation]]] = field(
        default_factory=lambda: defaultdict(list)
    )

    @property
    def pending_messages(self) -> int:
        return sum(map(len, self.outbox.values()))

    def emit(self, frame: AgentFrame) -> list[tuple[int, Observation]]:
        """Запомнить состояние для новых сообщений и достать готовые к доставке."""
        for emission in frame.emissions:
            observation = Observation(
                self.identifier, frame.tick, self.state + emission.noise
            )
            self.outbox[emission.arrival].append((emission.recipient, observation))
        return self.outbox.pop(frame.tick, [])

    def update(self, neighbors: tuple[int, ...], inbox: list[Observation]) -> int:
        newest: dict[int, Observation] = {}
        for observation in inbox:
            sender = observation.sender
            if sender not in neighbors or observation.sent_at <= self.last_seen.get(sender, -1):
                continue
            earlier = newest.get(sender)
            if earlier is None or observation.sent_at > earlier.sent_at:
                newest[sender] = observation

        corrections = []
        for sender in sorted(newest):
            observation = newest[sender]
            self.last_seen[sender] = observation.sent_at
            corrections.append(observation.value - self.state)
        state = self.state + self.alpha * fsum(corrections)
        if not isfinite(state):
            raise OverflowError("состояние агента вышло за конечный диапазон float")
        self.state = state
        return len(newest)
