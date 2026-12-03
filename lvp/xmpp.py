"""Транспорт SPADE и сервер XMPP на интерфейсе loopback."""

import asyncio
import json
import signal
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from math import isfinite
from tempfile import TemporaryDirectory

from pyjabber.server import Server
from pyjabber.server_parameters import Parameters
from spade.agent import Agent
from spade.behaviour import CyclicBehaviour
from spade.message import Message
from spade.template import Template

from .channel import AgentFrame
from .model import Observation, VotingAgent

DOMAIN = "localhost"
TAG = {"protocol": "local-voting"}
TIMEOUT = 15


def jid(identifier: int) -> str:
    return f"lvp-{identifier}@{DOMAIN}"


class Inbox(CyclicBehaviour):
    def __init__(self):
        super().__init__()
        self.observations: asyncio.Queue[Message] = asyncio.Queue()

    async def run(self):
        message = await self.receive(timeout=0.1)
        if message is not None:
            self.observations.put_nowait(message)


class XMPPAgent(Agent):
    def __init__(self, local: VotingAgent, password: str, port: int):
        super().__init__(jid(local.identifier), password, port=port)
        self.local = local
        self.inbox = Inbox()

    async def setup(self):
        self.add_behaviour(self.inbox, Template(metadata=TAG))

    async def close(self) -> None:
        try:
            if self.inbox.is_running:
                self.inbox.kill()
                await self.inbox.join(timeout=TIMEOUT)
        finally:
            try:
                if self.is_alive():
                    await self.stop()
                elif self.client is not None:
                    await self.client.disconnect()
            finally:
                self.container.unregister(str(self.jid))

    def check_connection(self) -> None:
        if self.client.disconnected_event.is_set():
            raise ConnectionError(f"Прервано XMPP-соединение агента {self.jid}")

    async def step(self, frame: AgentFrame) -> tuple[float, int, int]:
        self.check_connection()
        for recipient, observation in self.local.emit(frame):
            message = Message(
                to=jid(recipient),
                sender=str(self.jid),
                body=json.dumps([observation.sent_at, observation.value], allow_nan=False),
                metadata=TAG,
            )
            # Behaviour.send() может передать сообщение внутри процесса.
            # prepare() создаёт станзу, которую отправляет XMPP-клиент агента.
            message.prepare(self.client).send()

        observations = []
        expected = set(frame.expected)
        async with asyncio.timeout(TIMEOUT):
            while expected:
                message = await self.inbox.observations.get()
                sender = str(message.sender.bare)
                stamp, value = json.loads(message.body)
                if not sender.endswith(f"@{DOMAIN}") or not sender.startswith("lvp-"):
                    raise ValueError(f"Недопустимый отправитель: {sender}")
                identifier = int(sender.split("@", 1)[0].removeprefix("lvp-"))
                if sender != jid(identifier) or type(stamp) is not int or not isfinite(value):
                    raise ValueError(f"Недопустимое наблюдение: {message!r}")
                if (identifier, stamp) not in expected:
                    raise RuntimeError(f"Неожиданная доставка: {sender}, такт {stamp}")
                expected.remove((identifier, stamp))
                observations.append(Observation(identifier, stamp, value))
        self.check_connection()
        used = self.local.update(frame.neighbors, observations)
        return self.local.state, len(observations), used


class LoopbackServer(Server):
    @staticmethod
    def raise_exit(*signal_args):
        if signal_args:
            return Server.raise_exit(*signal_args)
        # PyJabber 0.5.0 calls this inside its client bind error handler.
        raise OSError("Не удалось открыть клиентский порт XMPP")


@asynccontextmanager
async def embedded_server(port: int) -> AsyncIterator[None]:
    """Own and close the same PyJabber server that SPADE embeds by default."""
    handlers = {
        signum: signal.getsignal(signum)
        for signum in (signal.SIGINT, signal.SIGABRT, signal.SIGTERM)
    }
    with TemporaryDirectory(prefix="lvp-xmpp-") as certs:
        server = LoopbackServer(Parameters(
            host=DOMAIN,
            client_port=port,
            server_port=0,
            bind_addresses=["127.0.0.1"],
            database_in_memory=True,
            message_persistence=False,
            cert_path=certs,
            plugins=[plugin for plugin in Parameters().plugins if plugin != "urn:xmpp:http:upload:0"],
        ))
        task = asyncio.create_task(server.start())
        ready = asyncio.create_task(server.ready.wait())
        try:
            try:
                await asyncio.wait((task, ready), timeout=TIMEOUT, return_when=asyncio.FIRST_COMPLETED)
                if task.done():
                    task.result()
                    raise RuntimeError("XMPP-сервер остановился до запуска")
                if not ready.done():
                    raise TimeoutError("Не удалось дождаться запуска XMPP-сервера")
            finally:
                for signum, handler in handlers.items():
                    signal.signal(signum, handler)
            yield
        finally:
            ready.cancel()
            task.cancel()
            await asyncio.gather(ready, task, return_exceptions=True)
