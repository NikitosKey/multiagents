import unittest
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from average.graph import Graph


class GraphTests(unittest.TestCase):
    def test_node_identifier_fits_the_run_prefixed_xmpp_address(self):
        valid = "a" * 990
        too_long = "a" * 991
        self.assertEqual(Graph.from_config({
            "root": valid, "values": {valid: 1}, "edges": [],
        }).root, valid)
        with self.assertRaisesRegex(ValueError, "invalid node ID"):
            Graph.from_config({"root": too_long, "values": {too_long: 1}, "edges": []})

    def test_exact_json_decimal(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "graph.json"
            path.write_text(
                '{"root":"a","values":{"a":0.123456789012345678901},"edges":[]}',
                encoding="utf-8",
            )
            graph = Graph.from_json(path)
        self.assertEqual(graph.values["a"], Fraction(123456789012345678901, 10**21))

    def test_rejects_disconnected_graph(self):
        with self.assertRaisesRegex(ValueError, "connected"):
            Graph.from_config({
                "root": "a",
                "values": {"a": 1, "b": 2, "c": 3},
                "edges": [["a", "b"]],
            })

    def test_rejects_invalid_edges(self):
        for edges in [[["a", "missing"]], [["a", "a"]], [["a", "b"], ["b", "a"]]]:
            with self.subTest(edges=edges), self.assertRaises(ValueError):
                Graph.from_config({"root": "a", "values": {"a": 1, "b": 2}, "edges": edges})

    def test_rejects_invalid_values(self):
        for value in [False, "1/0", "Infinity", None]:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "invalid value"):
                Graph.from_config({"root": "a", "values": {"a": value}, "edges": []})

    def test_rejects_unknown_root(self):
        with self.assertRaisesRegex(ValueError, "root"):
            Graph.from_config({"root": "b", "values": {"a": 1}, "edges": []})
