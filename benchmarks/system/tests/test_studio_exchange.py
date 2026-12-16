"""Remote accounting must not affect route selection, tickets or receipts."""

import json
from importlib.util import find_spec
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ml_system.studio import exchange, probe

if find_spec("psutil"):
    from ml_system.studio import relay, server


class HostProbe(unittest.TestCase):
    @unittest.skipUnless(find_spec("psutil"), "Studio dependency")
    def test_disabled_swap_counter_is_not_zero_or_a_failed_sample(self):
        with TemporaryDirectory() as d, patch.object(probe, "gpus", return_value=[]):
            with patch("psutil.swap_memory", side_effect=RuntimeError("disabled counter")):
                missing = probe.sample(d, first=True)
            self.assertIsNone(missing["swap"])
            self.assertGreater(missing["ram"], 0)
            with patch("psutil.swap_memory", return_value=SimpleNamespace(used=0)):
                self.assertEqual(probe.sample(d)["swap"], 0)

    def test_cpu_thermal_channels_are_not_interchangeable(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            self.assertEqual(probe.cpu_sensors(root), {})

            def chip(n, name, **entries):
                loc = root / f"hwmon{n}"
                loc.mkdir()
                (loc / "name").write_text(name)
                for k, (label, value) in entries.items():
                    (loc / (k + "_label")).write_text(label)
                    (loc / (k + "_input")).write_text(str(value))

            chip(0, "nvme", temp1=("Tdie", 88000))
            chip(
                1,
                "k10temp",
                temp1=("Tctl", 79000),
                temp2=("Tdie", 60000),
                temp3=("Tccd1", 43500),
                temp4=("Tccd2", 64250),
            )
            chip(
                2,
                "coretemp",
                temp1=("Package id 0", 59500),
                temp2=("Core 0", 54000),
                temp3=("Core 1", "broken"),
                temp4=("Core 2", 2000000),
                power1=("CPU package", 56780000),
                power2=("unknown", 90000000),
            )
            self.assertEqual(
                probe.cpu_sensors(root),
                dict(
                    control=79,
                    die=60,
                    ccd=64.25,
                    package=59.5,
                    core=54,
                    package_watts=56.78,
                ),
            )

    def test_linux_counters(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "dev"
            self.assertIsNone(probe.linux_net(p))
            p.write_text("lo: 6 0 0 0 0 0 0 0 6\neth0: 24 0 0 0 0 0 0 0 11\n")
            self.assertEqual(probe.linux_net(p), [30, 17])
            p.write_text("lo: 6 0\n")
            self.assertIsNone(probe.linux_net(p))


@unittest.skipUnless(find_spec("psutil"), "Studio dependency")
class Controller(unittest.TestCase):
    def test_controller_counts_message_bytes(self):
        reply = '{"x":"λ","exchange":"wrong"}\n'.encode()
        with (
            patch.object(
                subprocess, "run", return_value=SimpleNamespace(stdout=reply)
            ) as run,
            patch.object(exchange.time, "monotonic", side_effect=[11, 11.125]),
        ):
            data = server.peer_sample("lab")
        self.assertEqual(
            data["exchange"],
            dict(
                sent_bytes=len(run.call_args.kwargs["input"]),
                received_bytes=len(reply),
                elapsed_ms=125,
            ),
        )
        self.assertNotIn("lab", json.dumps(data))
        self.assertTrue(run.call_args.kwargs["check"])

    def test_route_reply_stays_exact(self):
        args = SimpleNamespace(
            remote_home="/private",
            ticket="ticket",
            peer="lab",
            checkout="/repo",
            python="/python",
        )
        response = dict(ticket=args.ticket, pair="pair", phase="park")
        reply = json.dumps(response).encode()
        transfers = []
        with patch.object(
            subprocess, "run", return_value=SimpleNamespace(stdout=reply)
        ) as run:
            self.assertEqual(
                relay.request(
                    args, "assign", transfers=transfers, phase="park", pair="pair"
                ),
                response,
            )
        body = run.call_args.kwargs["input"]
        self.assertNotIn("transfers", json.loads(body))
        self.assertEqual(transfers[0]["action"], "assign")
        self.assertEqual(transfers[0]["sent_bytes"], len(body))
        self.assertEqual(transfers[0]["received_bytes"], len(reply))
        self.assertNotIn("private", json.dumps(transfers))
        for err in (
            subprocess.TimeoutExpired("ssh", 35),
            subprocess.CalledProcessError(1, "ssh"),
        ):
            with (
                patch.object(subprocess, "run", side_effect=err),
                self.assertRaises(ValueError),
            ):
                relay.request(args, "assign", transfers=transfers)
        self.assertEqual(len(transfers), 1)
