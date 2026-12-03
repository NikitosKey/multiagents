import asyncio
import unittest
from collections import Counter
from fractions import Fraction
from itertools import combinations
from unittest.mock import AsyncMock, patch

from loguru import logger
from spade.container import Container
from spade.message import Message

from average.agents import EXPLORE, REJECT, REPORT, Echo, calculate, jid
from average.experiment import control_average
from average.graph import Graph
from average.xmpp import local_xmpp


class XmppAverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        logger.disable("pyjabber")
        cls.addClassCleanup(logger.enable, "pyjabber")
        cls.loop = asyncio.Runner()
        cls.addClassCleanup(cls.loop.close)
        cls.server = local_xmpp()
        cls.port = cls.loop.run(cls.server.__aenter__())
        cls.addClassCleanup(lambda: cls.loop.run(cls.server.__aexit__(None, None, None)))

    def check_average(self, graph: Graph, expected: Fraction):
        with (
            patch.object(Container, "send", side_effect=AssertionError("in-process shortcut")),
            self.assertLogs("average.agents", level="INFO") as interactions,
        ):
            result = self.loop.run(calculate(graph, self.port))
        self.assertEqual(result.mean, expected)
        self.assertEqual(result.count, len(graph.values))
        self.assertEqual(result.total, expected * result.count)
        self.assertEqual(control_average(graph).mean, expected)

        nodes = result.count
        edges = sum(map(len, graph.neighbors.values())) // 2
        metrics = result.metrics
        self.assertEqual((metrics.m, metrics.M), (4 * edges - 2 * (nodes - 1), 0))
        self.assertEqual((metrics.s, metrics.p, metrics.e), (2 * (nodes - 1), 1, 6 * nodes + 4 * edges))
        self.assertEqual(metrics.explore, 2 * edges - (nodes - 1))
        self.assertEqual(metrics.reject, 2 * (edges - (nodes - 1)))
        self.assertEqual(metrics.report, nodes - 1)
        self.assertEqual(metrics.control + metrics.report, metrics.m)

        sent = Counter()
        received = Counter()
        reports = Counter()
        for record in interactions.records:
            fields = record.getMessage().split()
            if "->" in fields:
                source, _, destination, kind, *_ = fields
                self.assertIn(destination, graph.neighbors[source])
                sent[source, destination, kind] += 1
                if kind == "report":
                    reports[source] += 1
            elif "<-" in fields:
                destination, _, source, kind, *_ = fields
                received[source, destination, kind] += 1
        self.assertEqual(sent, received)
        self.assertEqual(sum(sent.values()), metrics.m)
        self.assertEqual(reports, Counter(node for node in graph.values if node != graph.root))
        self.assertEqual(
            metrics.root_received,
            sum(count for (_, destination, _), count in received.items() if destination == graph.root),
        )

    def check_shape(self, edges, root="a"):
        graph = Graph.from_config({
            "root": root,
            "values": {"a": -7, "b": 0.125, "c": "3/7", "d": "3.5", "e": 0.125},
            "edges": [list(edge) for edge in edges],
        })
        self.check_average(graph, Fraction(-79, 140))

    def test_missing_report_times_out_and_next_run_succeeds(self):
        graph = Graph.from_config({
            "root": "a", "values": {"a": 0, "b": 2}, "edges": [["a", "b"]],
        })
        send_to = Echo.send_to

        def drop_report(echo, neighbor, kind, body=""):
            if kind != REPORT:
                send_to(echo, neighbor, kind, body)

        with patch.object(Echo, "send_to", drop_report), self.assertRaises(TimeoutError):
            self.loop.run(calculate(graph, self.port, timeout=1))
        self.check_average(graph, Fraction(1))

    def test_chain(self):
        self.check_shape(["ab", "bc", "cd", "de"])

    def test_star_with_root_at_leaf(self):
        self.check_shape(["ab", "ac", "ad", "ae"], root="e")

    def test_ring(self):
        self.check_shape(["ab", "bc", "cd", "de", "ea"])

    def test_complete(self):
        self.check_shape(combinations("abcde", 2))

    def test_arbitrary_connected(self):
        self.check_shape(["ab", "bc", "cd", "de", "bd", "ae", "be"], root="d")

    def test_equal_values(self):
        graph = Graph.from_config({
            "root": "b",
            "values": {"a": "-3/4", "b": "-0.75", "c": -0.75},
            "edges": [["a", "b"], ["b", "c"]],
        })
        self.check_average(graph, Fraction(-3, 4))

    def test_single_node(self):
        graph = Graph.from_config({"root": "a", "values": {"a": "3/7"}, "edges": []})
        self.check_average(graph, Fraction(3, 7))


class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_duplicate_parent_probe_does_not_replace_the_report(self):
        echo = Echo("middle", Fraction(3), ("root", "leaf"), False, "example")
        probe = Message(sender=jid("root", "example"), metadata={"kind": EXPLORE})
        report = Message(sender=jid("leaf", "example"), metadata={"kind": REPORT}, body='["6", 1]')
        with (
            patch.object(echo, "receive", AsyncMock(side_effect=[probe, probe, report])),
            patch.object(echo, "send_to") as send,
        ):
            for _ in range(3):
                await echo.run()
        self.assertEqual(send.call_args_list, [
            unittest.mock.call("leaf", EXPLORE),
            unittest.mock.call("root", REPORT, '["9", 2]'),
        ])

    async def test_reported_agent_rejects_late_probe_and_ignores_duplicate_report(self):
        echo = Echo("self", Fraction(1), ("parent", "child", "cross"), False, "example")
        messages = [
            Message(sender=jid("parent", "example"), metadata={"kind": EXPLORE}),
            Message(sender=jid("child", "example"), metadata={"kind": REPORT}, body='["2", 1]'),
            Message(sender=jid("child", "example"), metadata={"kind": REPORT}, body='["2", 1]'),
            Message(sender=jid("cross", "example"), metadata={"kind": REJECT}),
            Message(sender=jid("cross", "example"), metadata={"kind": EXPLORE}),
        ]
        with (
            patch.object(echo, "receive", AsyncMock(side_effect=messages)),
            patch.object(echo, "send_to") as send,
        ):
            for _ in messages:
                await echo.run()
        self.assertEqual((echo.total, echo.count, echo.additions), (3, 2, 2))
        self.assertEqual([call.args[:2] for call in send.call_args_list], [
            ("child", EXPLORE), ("cross", EXPLORE), ("parent", REPORT), ("cross", REJECT),
        ])


class ControlTests(unittest.TestCase):
    def test_direct_collection(self):
        graph = Graph.from_config({
            "root": "a",
            "values": {"a": "1/2", "b": "3/4", "c": -1},
            "edges": [["a", "b"], ["b", "c"]],
        })
        result = control_average(graph)
        self.assertEqual(result.mean, Fraction(1, 12))
        metrics = result.metrics
        self.assertEqual((metrics.m, metrics.M, metrics.s, metrics.p, metrics.e), (0, 2, 2, 1, 9))
        self.assertEqual(metrics.control, 0)
