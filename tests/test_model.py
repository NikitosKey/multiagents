from dataclasses import replace
from math import fsum
from pathlib import Path
from statistics import mean, pstdev

import pytest

from lvp.channel import AgentFrame, Channel, Emission
from lvp.config import Config, topology
from lvp.experiments import Run, scenarios
from lvp.model import Observation, VotingAgent
from lvp.simulation import observe


@pytest.fixture
def config():
    return Config.load(Path("configs/lvp.json"))


def test_alpha_is_bounded_by_all_allowed_degrees(config):
    assert config.max_degree == 5
    with pytest.raises(ValueError, match="alpha"):
        replace(config, alpha=0.2)
    assert replace(config, alpha=1 / 6).alpha == 1 / 6


def test_config_accepts_only_connected_undirected_topologies(config):
    with pytest.raises(ValueError, match="связным"):
        replace(config, topologies=(tuple(() for _ in config.values),))
    with pytest.raises(ValueError, match="неориентированным"):
        replace(config, topologies=(((1,), (), (), (), (), ()),))
    with pytest.raises(ValueError, match="повторные"):
        topology(2, [[0, 1], [1, 0]])


@pytest.mark.parametrize(("key", "value"), [
    ("alpha", 0), ("noise_stddev", -1), ("max_delay", 0.1),
    ("loss_probability", 1.1), ("epsilon", 0), ("max_iterations", 0), ("seed", -1),
])
def test_config_rejects_invalid_experiment_parameters(config, key, value):
    with pytest.raises(ValueError, match=key):
        replace(config, **{key: value})


def test_topology_advances_and_cycles(config):
    width = config.change_every
    assert config.graph_at(width - 1) == config.topologies[0]
    assert config.graph_at(width) == config.topologies[1]
    assert config.graph_at(2 * width) == config.topologies[2]
    assert config.graph_at(3 * width) == config.topologies[0]
    assert replace(config, change_every=0).graph_at(100) == config.topologies[0]


def test_broadcast_captures_past_state_and_adds_noise_once():
    sender = VotingAgent(0, 3.0, 0.25)
    assert sender.emit(AgentFrame(0, (1,), (Emission(1, 2, 0.125),), frozenset())) == []
    sender.update((1,), [Observation(1, 0, 7.0)])
    assert sender.state == 4.0
    assert sender.emit(AgentFrame(1, (1,), (), frozenset())) == []
    assert sender.emit(AgentFrame(2, (1,), (), frozenset())) == [(1, Observation(0, 0, 3.125))]


@pytest.mark.parametrize("reverse", [False, True])
def test_only_newest_delivery_from_each_current_neighbor_is_used(reverse):
    agent = VotingAgent(0, 4.0, 0.25)
    messages = [Observation(1, 3, 0.0), Observation(1, 5, 6.0),
                Observation(2, 4, 8.0), Observation(3, 5, 100.0)]
    assert agent.update((1, 2), messages[::-1] if reverse else messages) == 2
    assert agent.state == 5.5
    assert agent.update((1, 2), [Observation(1, 4, 100.0), Observation(2, 4, 400.0)]) == 0
    assert agent.update((1, 2), []) == 0
    assert agent.state == 5.5


def test_reappearing_neighbor_requires_a_newer_stamp_than_last_used():
    agent = VotingAgent(0, 0.0, 0.25)
    assert agent.update((1,), [Observation(1, 3, 4.0)]) == 1
    assert agent.update((2,), [Observation(1, 4, 200.0)]) == 0
    assert agent.state == 1.0
    assert agent.update((1,), [Observation(1, 2, 100.0), Observation(1, 5, 5.0)]) == 1
    assert agent.state == 2.0


def test_one_sided_delivery_changes_mean():
    a, b = VotingAgent(0, 0.0, 0.25), VotingAgent(1, 2.0, 0.25)
    a.update((1,), [Observation(1, 0, b.state)])
    b.update((0,), [])
    assert (a.state, b.state) == (0.5, 2.0)
    assert fsum((a.state, b.state)) / 2 == 1.25


def test_channel_reproducibility_and_total_loss(config):
    first, second = Channel(config), Channel(config)
    for tick in range(20):
        assert first.frames(tick) == second.frames(tick)
    assert (first.sent, first.lost) == (second.sent, second.lost)
    assert 0 < first.lost < first.sent

    total_loss = Channel(replace(config, loss_probability=1.0))
    for tick in range(5):
        assert all(not frame.emissions and not frame.expected for frame in total_loss.frames(tick))
    assert total_loss.sent == total_loss.lost > 0


def test_channel_gaussian_has_configured_scale(config):
    channel = Channel(replace(config, loss_probability=0))
    noise = [emission.noise for tick in range(400) for frame in channel.frames(tick)
             for emission in frame.emissions]
    assert abs(mean(noise)) < config.noise_stddev / 10
    assert pstdev(noise) == pytest.approx(config.noise_stddev, rel=0.05)


def test_reports_consensus_separately_from_convergence_to_mean(config):
    initial = observe(0, config.values, 2.0, 0, 0, 0, 0, 0)
    same_wrong_value = observe(1, (3.0,) * len(config.values), 2.0, 6, 4, 1, 1, 2)
    row = Run("loss", config, [initial, same_wrong_value]).summary()
    assert row["consensus"] is True
    assert row["average_consensus"] is False
    assert row["first_consensus"] == 1
    assert row["first_average_consensus"] is None
    assert row["sent"] == row["delivered"] + row["lost"] + row["pending"]


def test_rejects_overflow_in_local_update_and_report():
    agent = VotingAgent(0, -1e308, 0.25)
    with pytest.raises(OverflowError, match="состояние агента"):
        agent.update((1,), [Observation(1, 0, 1e308)])
    with pytest.raises(OverflowError, match="метрики"):
        observe(0, (-1e308, 1e308), 0.0, 0, 0, 0, 0, 0)


def test_experiment_scenarios_share_values_and_isolate_impairments(config):
    cases = list(scenarios(config, [17, 41]))
    assert len(cases) == 10
    flags = {
        "static": (False, False, False, False),
        "dynamic": (True, False, False, False),
        "noise": (False, True, False, False),
        "delay": (False, False, True, False),
        "loss": (False, False, False, True),
        "all": (True, True, True, True),
    }
    for scenario, run_config in cases:
        assert run_config.values == config.values
        assert run_config.alpha == config.alpha
        assert run_config.max_iterations == config.max_iterations
        assert tuple(map(bool, (run_config.change_every, run_config.noise_stddev,
                               run_config.max_delay, run_config.loss_probability))) == flags[scenario]


def test_configuration_value_count_must_match_agent_count(tmp_path):
    import json

    payload = json.loads(Path("configs/lvp.json").read_text())
    payload["agent_count"] += 1
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="agent_count"):
        Config.load(path)


def test_clean_frames_emit_and_expect_each_direction_of_each_edge(config):
    clean = replace(config, noise_stddev=0, max_delay=0, loss_probability=0)
    channel = Channel(clean)
    for tick in range(2 * clean.change_every):
        for frame, neighbors in zip(channel.frames(tick), clean.graph_at(tick)):
            assert frame.neighbors == neighbors
            assert frame.emissions == tuple(Emission(peer, tick, 0) for peer in neighbors)
            assert frame.expected == {(peer, tick) for peer in neighbors}
    assert channel.lost == 0


def test_message_balance_rejects_an_independently_counted_missing_packet():
    with pytest.raises(RuntimeError, match="баланс"):
        observe(1, (0.0,), 0.0, 3, 1, 1, 0, 0)


def test_delay_without_loss_can_change_consensus_value():
    a, b = VotingAgent(0, 0.0, 0.5), VotingAgent(1, 2.0, 0.5)
    a.update((1,), [Observation(1, 0, 2.0)])
    b.update((0,), [])
    assert (a.state, b.state) == (1.0, 2.0)

    a.update((1,), [Observation(1, 1, 2.0)])
    b.update((0,), [Observation(0, 0, 0.0), Observation(0, 1, 1.0)])
    assert (a.state, b.state) == (1.5, 1.5)
