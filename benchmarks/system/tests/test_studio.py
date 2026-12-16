"""Admission, isolation, provenance and repeatable public UI checks."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPConnection
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from ml_system import methods

HERE = Path(__file__).resolve().parents[1]
PSUTIL = find_spec("psutil") is not None
if PSUTIL:
    from ml_system.studio import runtime as rt, server


class MethodsTest(unittest.TestCase):
    def test_receipts_and_task_weight(self):
        from benchmarks.system.studio.review import summary

        data = json.loads((HERE / "studio/rounds.json").read_bytes())
        report = summary(data)
        self.assertEqual((report["records"], report["splits"], report["reordered"]), (96, 32, 9))
        self.assertEqual(report["contrasts"]["transfer_vs_adaptive"]["count"], {"tie": 18})
        data["results"][0]["choice"] = "post hoc"
        with self.assertRaises(ValueError):
            summary(data)

    def test_schema_and_negative(self):
        rows = methods.cards()
        self.assertEqual(len([r for r in rows if "commit" in r]), 46)
        self.assertEqual(len({r["url"] for r in rows}), len(rows))
        self.assertNotIn("mlfinlab", {r["id"] for r in methods.eligible([])})

    def test_exclude_aliases(self):
        denied = [
            "https://www.kaggle.com/competitions/optiver-trading-at-the-close/overview",
            "connectome",
            "IMC",
        ]
        pool = list(methods.eligible(denied))
        self.assertFalse(any(c["id"].startswith(("optiver", "wunder", "imc-")) for c in pool))

    def test_bilingual(self):
        self.assertEqual(methods.rank("стакан заявки очередь лимитки исполнение")[0]["id"], "hftbacktest")
        rows = methods.rank("queue position orders", unavailable=["book-events"], limit=40)
        self.assertTrue(all("book-events" not in c["requires"] for c in rows))

    def test_published_transfer(self):
        root = HERE / "studio"
        row = json.loads((root / "results.json").read_bytes())
        choice = row["choice"]
        self.assertEqual(
            sha256((root / "transfer.py").read_bytes()).hexdigest(), choice["implementation"]
        )
        self.assertEqual(sha256(json.dumps(choice, sort_keys=True).encode()).hexdigest(), row["receipt"])
        self.assertEqual(choice["inputs"], json.loads((root / "partitions.json").read_bytes()))
        self.assertEqual(
            choice["selected"],
            min(choice["development"], key=lambda k: choice["development"][k]["log_loss"]),
        )
        self.assertEqual(row["held_rows"], 8369)


@unittest.skipUnless(PSUTIL, "Optional local Studio requirements")
class StudioTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = rt.dbdir(Path(temp.name) / "jobs")
        self.host = dict(cpu=10, cores=12, ram=16, available=12, free=32, gpus=[])
        self.csv = self.home / "private.csv"
        self.csv.write_text("x,y\n1,0\n")
        self.card = rt.ROOT / "examples/arena/card.json"

    def add(self, **kwargs):
        return rt.register(self.home, "run", rt.request(), csv=self.csv, card=self.card, **kwargs)

    def test_resource_limits(self):
        for k, v in (("cpu", 96), ("free", 2.01), ("available", 0.4)):
            self.assertTrue(rt.admit(dict(self.host, **{k: v}), [], rt.request(), "background", 2)[0])
        for x in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                rt.request(ram=x)

    def test_one_gpu_per_job(self):
        host = dict(self.host, gpus=[dict(used=1, total=16, busy=0, uuid="card")])
        self.assertEqual(rt.admit(host, [], rt.request(vram=12), "balanced", 2), ("", "card"))
        held = [dict(rt.request(), gpu="card")]
        self.assertTrue(rt.admit(host, held, rt.request(vram=12), "balanced", 2)[0])

    def test_pause_and_atomic_claim(self):
        key = self.add()
        rt.settings(self.home, paused=True)
        self.assertIsNone(rt.claim(self.home, self.host))
        rt.settings(self.home, paused=False)
        with ThreadPoolExecutor(4) as pool:
            got = list(pool.map(lambda _: rt.claim(self.home, self.host), range(4)))
        self.assertEqual(got.count(key), 1)
        self.assertEqual(got.count(None), 3)

    def test_changed_input(self):
        key = self.add()
        self.assertEqual(rt.claim(self.home, self.host), key)
        self.csv.write_text("mutated")
        self.assertEqual(rt.execute(self.home, key), 1)
        self.assertEqual(rt.snapshot(self.home)["jobs"][0]["status"], "failed")

    def test_ledger_snapshot_and_reservation(self):
        with self.assertRaises(ValueError):
            self.add(transfer=True)
        key = self.add()
        rt.update(self.home, key, status="done", started=10, ended=20, peak=2)
        again = self.add()
        row = next(j for j in rt.snapshot(self.home)["jobs"] if j["id"] == again)
        self.assertEqual(row["ask"]["ram"], 2.5)
        self.assertEqual(row["estimate"], 10)
        ledger = self.home / "old.jsonl"
        ledger.write_text("snapshot")
        key = self.add(memory=ledger)
        ledger.write_text("changed")
        self.assertEqual((self.home / key / "development.jsonl").read_text(), "snapshot")

    def test_no_remote_commands(self):
        for bad in ("-t", "bad host", "x;echo", "@target", "name:port"):
            with self.assertRaises(ValueError):
                server.peer_sample(bad)

    def test_foreground_metrics(self):
        token = "DO_NOT_DISPLAY_123"
        key = rt.register(self.home, "steps", rt.request())
        self.assertIsNone(rt.claim(self.home, self.host))
        self.assertEqual(rt.claim(self.home, self.host, key), key)
        code = "import os;print('" + token + "');assert os.environ['CUDA_VISIBLE_DEVICES']==''"
        self.assertEqual(rt.execute(self.home, key, [sys.executable, "-c", code]), 0)
        file = self.home / key / "metrics.jsonl"
        with patch.dict(os.environ, RIGORML_METRICS=str(file)):
            rt.emit(2, "rmse", 2.5)
            with self.assertRaises(ValueError):
                rt.emit(3, "rmse", float("nan"))
        with file.open("a") as out:
            out.write('{"partial"')
        snap = rt.snapshot(self.home)
        self.assertNotIn(token, json.dumps(snap))
        self.assertEqual(snap["jobs"][0]["data"]["points"], [[2, "rmse", 2.5, "Training"]])

    def test_control_scope(self):
        self.add()
        with server.make_server(self.home, 0, {}, True) as httpd:
            self.assertGreaterEqual(httpd.request_queue_size, len(server.FILES) + 1)
            thread = threading.Thread(target=httpd.serve_forever)
            thread.start()
            try:

                def query(method, path, **headers):
                    client = HTTPConnection("127.0.0.1", httpd.server_port, timeout=2)
                    client.request(method, path, headers=headers)
                    res = client.getresponse()
                    answer = res.status, res.read()
                    client.close()
                    return answer

                self.assertEqual(query("GET", "/api/state", Host="bad.test")[0], 403)
                self.assertEqual(query("GET", "/../runtime.py")[0], 404)
                self.assertEqual(query("POST", "/api/pause")[0], 403)
                _, raw = query("GET", "/api/state")
                self.assertNotIn(b"private.csv", raw)
                h = {"X-Studio-Token": json.loads(raw)["control"], "Origin": "http://bad.test"}
                self.assertEqual(query("POST", "/api/pause", **h)[0], 403)
                h["Origin"] = f"http://127.0.0.1:{httpd.server_port}"
                self.assertEqual(query("POST", "/api/pause", **h)[0], 200)
                self.assertTrue(rt.settings(self.home)["paused"])
                self.assertEqual(query("POST", "/api/run", **h)[0], 404)
            finally:
                httpd.shutdown()
                thread.join()
