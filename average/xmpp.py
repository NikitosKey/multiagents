import asyncio
import signal
from contextlib import asynccontextmanager
from tempfile import TemporaryDirectory

from pyjabber.server import Server
from pyjabber.server_parameters import Parameters

HOST = "127.0.0.1"


@asynccontextmanager
async def local_xmpp():
    """Run one loopback XMPP server for the lifetime of the CLI or test suite."""
    defaults = Parameters()
    with TemporaryDirectory(prefix="average-xmpp-") as directory:
        server = Server(Parameters(
            host=HOST,
            bind_addresses=[HOST],
            client_port=0,
            server_port=0,
            database_in_memory=True,
            cert_path=directory,
            # Skip upload and the admin HTTP listener, keep PyJabber's required PubSub.
            plugins=[plugin for plugin in defaults.plugins if plugin != "urn:xmpp:http:upload:0"],
            items={key: item for key, item in defaults.items.items() if key != "upload.$"},
        ))
        signals = (signal.SIGINT, signal.SIGABRT, signal.SIGTERM)
        handlers = {sig: signal.getsignal(sig) for sig in signals}
        task = asyncio.create_task(server.start())
        ready = asyncio.create_task(server.ready.wait())
        try:
            try:
                await asyncio.wait((task, ready), timeout=10, return_when=asyncio.FIRST_COMPLETED)
                if task.done():
                    task.result()
                    raise RuntimeError("XMPP server stopped before it was ready")
                if not ready.done():
                    raise TimeoutError("XMPP server startup timed out")
            finally:
                for sig, handler in handlers.items():
                    signal.signal(sig, handler)
            # PyJabber 0.5.0 exposes the bound ephemeral port on the listener.
            yield server._client_listener.sockets[0].getsockname()[1]
        finally:
            ready.cancel()
            task.cancel()
            await asyncio.gather(ready, task, return_exceptions=True)
