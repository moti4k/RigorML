"""Test a disposable Studio across browsers and verify a read-only restart on this OS."""

from contextlib import contextmanager
import json
from pathlib import Path
import platform
import sys
import tempfile
import threading
from urllib.request import urlopen

from ml_system.studio.server import make_server
from ml_system.studio import runtime

from . import ui_test


@contextmanager
def serve(home, manage):
    with make_server(home, 0, {}, manage) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def main():
    if any(arg.split("=")[0] in ("--file", "--port") for arg in sys.argv[1:]):
        raise ValueError("This test owns its server and queue")
    print(platform.platform(), flush=True)
    with tempfile.TemporaryDirectory() as folder:
        home = runtime.dbdir(Path(folder) / "only")
        runtime.settings(home, paused=False)
        with serve(home, True) as port:
            original = sys.argv
            try:
                sys.argv = [*original, "--port", str(port)]
                ui_test.main()
            finally:
                sys.argv = original
            assert not runtime.settings(home)["paused"]
            runtime.settings(home, paused=True)
        with serve(home, False) as port:
            with urlopen(f"http://127.0.0.1:{port}/api/state", timeout=15) as response:
                state = json.load(response)
            assert state["control"] is None
            assert json.dumps(str(home))[1:-1] not in json.dumps(state)
            assert runtime.settings(home)["paused"]
            print("Paused queue persisted. Read-only restart OK.")


if __name__ == "__main__":
    main()
