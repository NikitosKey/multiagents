import json
import re
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path


@dataclass(frozen=True)
class Graph:
    values: dict[str, Fraction]
    neighbors: dict[str, tuple[str, ...]]
    root: str

    @classmethod
    def from_json(cls, path: Path) -> "Graph":
        with path.open(encoding="utf-8") as file:
            return cls.from_config(json.load(file, parse_float=Decimal))

    @classmethod
    def from_config(cls, config: dict) -> "Graph":
        if not isinstance(config, dict):
            raise ValueError("config must be a JSON object")
        raw_values = config.get("values")
        if not isinstance(raw_values, dict) or not raw_values:
            raise ValueError("values must be a non-empty object")

        values = {}
        # XMPP allows 1023 octets in a localpart; reserve 33 for the run prefix.
        max_node_id_length = 990
        for node, value in raw_values.items():
            if (
                not isinstance(node, str)
                or len(node) > max_node_id_length
                or re.fullmatch(r"[a-z0-9_-]+", node) is None
            ):
                raise ValueError(f"invalid node ID {node!r}")
            try:
                if type(value) not in (int, float, Decimal, str):
                    raise ValueError("unsupported value type")
                values[node] = Fraction(str(value))
            except (ValueError, ZeroDivisionError) as error:
                raise ValueError(f"invalid value for node {node!r}: {value!r}") from error

        root = config.get("root")
        if not isinstance(root, str) or root not in values:
            raise ValueError("root must be a node ID from values")

        edges = config.get("edges")
        if not isinstance(edges, list):
            raise ValueError("edges must be an array of pairs")
        adjacency = {node: set() for node in values}
        for edge in edges:
            if (
                not isinstance(edge, list)
                or len(edge) != 2
                or any(not isinstance(node, str) or node not in values for node in edge)
            ):
                raise ValueError(f"invalid edge {edge!r}")
            left, right = edge
            if left == right or right in adjacency[left]:
                raise ValueError(f"self-loop or repeated edge {edge!r}")
            adjacency[left].add(right)
            adjacency[right].add(left)

        visited = {root}
        frontier = [root]
        while frontier:
            for neighbor in adjacency[frontier.pop()] - visited:
                visited.add(neighbor)
                frontier.append(neighbor)
        if len(visited) != len(values):
            raise ValueError("graph must be connected")
        neighbors = {node: tuple(sorted(nodes)) for node, nodes in adjacency.items()}
        return cls(values, neighbors, root)
