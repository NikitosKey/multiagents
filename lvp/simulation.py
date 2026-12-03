"""Запуск логических тактов и наблюдение за экспериментом."""

import asyncio
from dataclasses import dataclass
from math import fsum, isfinite

from .channel import Channel
from .config import Config
from .model import VotingAgent
from .xmpp import TIMEOUT, XMPPAgent


@dataclass(frozen=True)
class Sample:
    iteration: int
    states: tuple[float, ...]
    true_mean: float
    current_mean: float
    error: float
    disagreement: float
    sent: int
    delivered: int
    lost: int
    pending: int
    discarded: int


def observe(
    iteration: int,
    states: tuple[float, ...],
    true_mean: float,
    sent: int,
    delivered: int,
    lost: int,
    pending: int,
    discarded: int,
) -> Sample:
    if min(sent, delivered, lost, pending, discarded) < 0 or (
        sent != delivered + lost + pending or discarded > delivered
    ):
        raise RuntimeError(f"Нарушен баланс сообщений на итерации {iteration}")
    current_mean = fsum(states) / len(states)
    error = max(abs(state - true_mean) for state in states)
    disagreement = max(states) - min(states)
    if not all(map(isfinite, (current_mean, error, disagreement))):
        raise OverflowError("метрики вышли за конечный диапазон float")
    return Sample(
        iteration, states, true_mean, current_mean, error, disagreement,
        sent, delivered, lost, pending, discarded,
    )


async def simulate(config: Config, port: int, password: str) -> list[Sample]:
    true_mean = fsum(config.values) / len(config.values)
    samples = [observe(0, config.values, true_mean, 0, 0, 0, 0, 0)]
    agents = [
        XMPPAgent(VotingAgent(node, state, config.alpha), password, port)
        for node, state in enumerate(config.values)
    ]
    channel = Channel(config)
    delivered = discarded = 0

    try:
        # PyJabber регистрирует новых пользователей перед первой отправкой.
        async with asyncio.timeout(TIMEOUT):
            async with asyncio.TaskGroup() as group:
                for agent in agents:
                    group.create_task(agent.start())
        for tick in range(config.max_iterations):
            frames = channel.frames(tick)
            async with asyncio.TaskGroup() as group:
                steps = [
                    group.create_task(agent.step(frame))
                    for agent, frame in zip(agents, frames)
                ]
            states = []
            for step in steps:
                state, arrived, used = step.result()
                states.append(state)
                delivered += arrived
                discarded += arrived - used
            samples.append(observe(
                tick + 1, tuple(states), true_mean, channel.sent, delivered, channel.lost,
                sum(agent.local.pending_messages for agent in agents), discarded,
            ))
    finally:
        await asyncio.gather(*(agent.close() for agent in agents))

    return samples
