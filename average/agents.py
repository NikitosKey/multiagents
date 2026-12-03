import asyncio
import json
import logging
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from uuid import uuid4

from spade.agent import Agent
from spade.behaviour import CyclicBehaviour
from spade.message import Message
from spade.template import Template

from .graph import Graph
from .xmpp import HOST

logger = logging.getLogger(__name__)

EXPLORE = "explore"
REJECT = "reject"
REPORT = "report"


@dataclass(frozen=True)
class Metrics:
    m: int
    M: int
    s: int
    p: int
    e: int
    explore: int = 0
    reject: int = 0
    report: int = 0
    root_received: int = 0

    @property
    def control(self) -> int:
        return self.explore + self.reject


@dataclass(frozen=True)
class Result:
    mean: Fraction
    total: Fraction
    count: int
    metrics: Metrics


def jid(node: str, thread: str) -> str:
    return f"{thread}-{node}@{HOST}"


class Echo(CyclicBehaviour):
    def __init__(
        self, node: str, value: Fraction, neighbors: tuple[str, ...],
        is_root: bool, thread: str,
    ):
        super().__init__()
        self.node = node
        self.neighbors = neighbors
        self.is_root = is_root
        self.thread = thread
        self.parent = None
        self.pending = set(neighbors)
        self.total = value
        self.count = 1
        self.reported = False

        self.finished = asyncio.get_running_loop().create_future()
        self.sent = Counter()
        self.received = 0
        self.additions = 0
        self.divisions = 0

    @property
    def memory_cells(self) -> int:
        # Own ID, root flag, parent slot, sum, count, reported flag,
        # plus neighbor IDs and the initially full set of pending answers.
        return 6 + 2 * len(self.neighbors)

    def send_to(self, neighbor: str, kind: str, body: str = "") -> None:
        if neighbor not in self.neighbors:
            raise RuntimeError(f"{self.node} cannot send to non-neighbor {neighbor}")
        message = Message(
            to=jid(neighbor, self.thread),
            sender=str(self.agent.jid),
            thread=self.thread,
            metadata={"kind": kind},
            body=body or kind,  # Slixmpp needs a body for the normal message event.
        )
        # Behaviour.send can route within the process. Use the actual XMPP stream.
        message.prepare(self.agent.client).send()
        self.sent[kind] += 1
        logger.info("%s -> %s %s%s", self.node, neighbor, kind, f" {body}" if body else "")

    def explore(self) -> None:
        for neighbor in self.neighbors:
            if neighbor != self.parent:
                self.send_to(neighbor, EXPLORE)
        self.finish_if_ready()

    def finish_if_ready(self) -> None:
        if self.pending or self.reported:
            return
        self.reported = True
        if self.is_root:
            mean = self.total / self.count
            self.divisions += 1
            logger.info("Корень %s: среднее %s", self.node, mean)
            self.finished.set_result(mean)
        else:
            body = json.dumps([str(self.total), self.count])
            self.send_to(self.parent, REPORT, body)

    async def run(self) -> None:
        message = await self.receive(timeout=0.1)
        if message is None:
            return

        sender = message.sender.user.removeprefix(f"{self.thread}-")
        if sender not in self.neighbors or message.sender.bare != jid(sender, self.thread):
            raise RuntimeError(f"{self.node} received message from non-neighbor {message.sender}")

        self.received += 1
        kind = message.get_metadata("kind")
        payload = f" {message.body}" if kind == REPORT else ""
        logger.info("%s <- %s %s%s", self.node, sender, kind, payload)
        if kind == EXPLORE:
            if sender == self.parent:
                # A duplicate parent probe must never compete with our REPORT.
                return
            if self.is_root or self.parent is not None:
                self.send_to(sender, REJECT)
            else:
                self.parent = sender
                self.pending.remove(sender)
                self.explore()
            return

        if kind not in (REJECT, REPORT):
            raise RuntimeError(f"unexpected message kind: {kind!r}")
        if not self.is_root and self.parent is None:
            raise RuntimeError(f"{self.node} received an answer before exploring")
        if sender not in self.pending:
            return  # A duplicate answer cannot contribute a second time.
        if kind == REPORT:
            total, count = json.loads(message.body)
            if type(total) is not str or type(count) is not int or count < 1:
                raise ValueError(f"invalid report from {sender}")
            self.total += Fraction(total)
            self.count += count
            self.additions += 2
        self.pending.remove(sender)
        self.finish_if_ready()

    async def on_end(self) -> None:
        if self.is_killed() and isinstance(self.exit_code, Exception):
            if not self.finished.done():
                self.finished.set_exception(self.exit_code)


class AverageAgent(Agent):
    def __init__(
        self, node: str, value: Fraction, neighbors: tuple[str, ...],
        is_root: bool, thread: str, port: int,
    ):
        super().__init__(jid(node, thread), uuid4().hex, port=port)
        self.echo = Echo(node, value, neighbors, is_root, thread)

    async def setup(self) -> None:
        self.add_behaviour(self.echo, Template(thread=self.echo.thread))


async def stop(agent: AverageAgent) -> None:
    try:
        # SPADE only disconnects authenticated agents that reached the alive state.
        if agent.client is not None and not agent.is_alive():
            await agent.client.disconnect(wait=0)
        await agent.stop()
        if agent.echo.is_running:
            await agent.echo.join(timeout=1)
    finally:
        agent.container.unregister(str(agent.jid))
        if not agent.echo.finished.done():
            agent.echo.finished.cancel()


async def calculate(graph: Graph, port: int, timeout: float = 30) -> Result:
    thread = uuid4().hex
    agents = {
        node: AverageAgent(node, value, graph.neighbors[node], node == graph.root, thread, port)
        for node, value in graph.values.items()
    }
    root = agents[graph.root].echo
    echoes = [agent.echo for agent in agents.values()]
    try:
        async with asyncio.timeout(timeout):
            async with asyncio.TaskGroup() as starts:
                for agent in agents.values():
                    starts.create_task(agent.start())

            root.explore()
            completed, _ = await asyncio.wait(
                [echo.finished for echo in echoes], return_when=asyncio.FIRST_COMPLETED
            )
            for finished in completed:
                finished.result()
        sent = sum((echo.sent for echo in echoes), Counter())
        return Result(
            root.finished.result(),
            root.total,
            root.count,
            Metrics(
                m=sent.total(),
                M=0,
                s=sum(echo.additions for echo in echoes),
                p=sum(echo.divisions for echo in echoes),
                e=sum(echo.memory_cells for echo in echoes),
                explore=sent[EXPLORE],
                reject=sent[REJECT],
                report=sent[REPORT],
                root_received=root.received,
            ),
        )
    finally:
        await asyncio.gather(*(stop(agent) for agent in agents.values()))
