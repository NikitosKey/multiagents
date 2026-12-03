import asyncio
import socket
from dataclasses import replace
from pathlib import Path

import pytest
from loguru import logger
from spade.container import Container

from lvp.config import Config
from lvp.experiments import execute, scenarios
from lvp.xmpp import jid


def test_spade_over_xmpp_preserves_ideal_mean_and_reproduces_impairments(monkeypatch):
    async def short_circuit(*args, **kwargs):
        pytest.fail("sending through the same-process SPADE Container bypasses XMPP")

    monkeypatch.setattr(Container, "send", short_circuit)
    logger.disable("pyjabber")
    config = replace(Config.load(Path("configs/lvp.json")), max_iterations=80)
    cases = list(scenarios(config, [config.seed]))
    ideal, dynamic = cases[:2]
    all_impairments = cases[-1]
    single = replace(config, values=(1.5,), topologies=(((),),), max_iterations=2)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    async def exercise():
        runs = await execute([ideal, dynamic, all_impairments, all_impairments, ("custom", single)], port)
        assert all(not Container().has_agent(jid(node)) for node in range(len(config.values)))
        assert not any(task.get_coro().__qualname__ == "CyclicBehaviour._start"
                       for task in asyncio.all_tasks())
        return runs

    static_run, dynamic_run, impaired_run, repeated_run, singleton = asyncio.run(exercise())

    assert static_run.samples[1].states == pytest.approx(
        [5.075, -1.925, 2.5, 6.925, -0.375, 1.8]
    )
    for run in (static_run, dynamic_run):
        assert run.summary()["average_consensus"]
        for sample in run.samples:
            assert sample.current_mean == pytest.approx(sample.true_mean)
            assert sample.sent == sample.delivered
            assert sample.lost == sample.pending == sample.discarded == 0

    assert impaired_run.samples == repeated_run.samples
    assert impaired_run.samples[-1].lost > 0
    assert impaired_run.samples[-1].discarded > 0
    assert any(sample.pending > 0 for sample in impaired_run.samples)
    assert any(abs(sample.current_mean - sample.true_mean) > config.epsilon
               for sample in impaired_run.samples)
    for sample in impaired_run.samples:
        assert sample.pending >= 0
        assert sample.sent == sample.delivered + sample.lost + sample.pending
    assert singleton.summary()["average_consensus"]
    assert singleton.samples[-1].sent == 0
