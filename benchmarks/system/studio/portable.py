"""Test a disposable Studio across browsers and verify a read-only restart on this OS."""

from contextlib import contextmanager
import json
from pathlib import Path
import platform
import sys
import tempfile
import threading
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from ml_system.studio.server import make_server
from ml_system.studio import runtime

from . import ui_test


@contextmanager
def serve(home, manage):
    sample = runtime.sample(home, first=True)
    # Force the redaction path even on machines without a GPU.
    sample["gpus"] = [
        dict(name="Example", uuid="private-device-id", used=0, total=1, busy=0)
    ]
    with make_server(home, 0, {"Local": [sample]}, manage) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def state(port, home):
    with urlopen(f"http://127.0.0.1:{port}/api/state", timeout=15) as response:
        data = json.load(response)
    body = json.dumps(data)
    for private in (
        str(home),
        "private-device-id",
        "hidden-input.csv",
        "private-row-value",
    ):
        assert json.dumps(private)[1:-1] not in body, (
            "Private value returned to browser"
        )
    assert len(data["jobs"]) == 1
    assert data["jobs"][0]["held"]
    return data


def deny_resume(port, token):
    base = f"http://127.0.0.1:{port}"
    request = Request(
        base + "/api/resume",
        method="POST",
        headers={"Origin": base, "X-Studio-Token": token},
    )
    try:
        with urlopen(request, timeout=15):
            raise AssertionError("Previous session can still modify queue")
    except HTTPError as error:
        with error:
            assert error.code == 403


def main():
    if any(arg.split("=")[0] in ("--file", "--port") for arg in sys.argv[1:]):
        raise ValueError("This test owns its server and queue")
    print(platform.platform(), flush=True)
    with tempfile.TemporaryDirectory() as folder:
        home = runtime.dbdir(Path(folder) / "only")
        csv = home / "hidden-input.csv"
        csv.write_text("a,b\nprivate-row-value,2\n", encoding="utf-8")
        key = runtime.register(
            home,
            "Test queue",
            runtime.request(),
            csv=csv,
            card=runtime.ROOT / "examples/arena/card.json",
            hold=True,
        )
        runtime.settings(home, paused=False)
        with serve(home, True) as port:
            token = state(port, home)["control"]
            assert token
            original = sys.argv
            try:
                sys.argv = [*original, "--port", str(port)]
                with patch(
                    "ml_system.studio.server.arrange", wraps=runtime.arrange
                ) as actions:
                    ui_test.main(require_queue=True)
                assert [call.args[1:] for call in actions.call_args_list] == [
                    (key, action) for action in ("release", "first", "hold")
                ], "Browser did not exercise the queue"
                print("Released, moved to front and held the test job.")
            finally:
                sys.argv = original
            assert not runtime.settings(home)["paused"]
            runtime.settings(home, paused=True)
        for manage in (False, True):
            with serve(home, manage) as port:
                restart = state(port, home)
                if manage:
                    assert restart["control"] and restart["control"] != token
                else:
                    assert restart["control"] is None
                deny_resume(port, token)
                assert runtime.settings(home)["paused"]
        print("Paused queue, held task, redaction and session isolation OK.")


if __name__ == "__main__":
    main()
