"""Public fields of the read-only Studio panel."""

import json
from pathlib import Path
import tempfile
import unittest

from ml_system.studio import study


class Panel(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "nominations.json"

    def test_no_default_attachment(self):
        self.assertIsNone(study.snapshot())
        self.assertEqual(study.snapshot(self.root), {"error": True})
        self.assertTrue(study.snapshot(panel=self.path)["panel_error"])

    def test_minimal_receipts_only(self):
        receipts = [
            dict(
                role="inventor",
                seconds=3,
                prompt="private",
                usage=[dict(input_tokens=56, output_tokens=13)],
            )
        ]
        votes = dict(inventor=dict(id="new-rule", reason="private"))
        for panel in [
            dict(receipts=receipts, nominations=votes),
            dict(
                costs=[dict(receipts=receipts, tasks=["private"])],
                choices={"private": votes},
            ),
        ]:
            self.path.write_text(json.dumps(panel))
            view = study.snapshot(panel=self.path)
            self.assertNotIn("private", json.dumps(view))
            self.assertEqual(
                view["panel"],
                [
                    dict(
                        role="inventor",
                        tasks=1,
                        seconds=3,
                        inputs=56,
                        outputs=13,
                        proposals=["new-rule"],
                    )
                ],
            )
        self.path.write_text('{"receipts":[{"role":"engineer","seconds":NaN}]}')
        self.assertTrue(study.snapshot(panel=self.path)["panel_error"])

    def test_links_and_oversized_records(self):
        self.path.write_bytes(b" " * (4 * 1024 * 1024) + b"{}")
        with self.assertRaises(ValueError):
            study.local(self.root, self.path.name)
        if hasattr(Path, "symlink_to"):
            link = self.root / "link"
            try:
                link.symlink_to(self.path)
            except OSError:
                self.skipTest("symlink support disabled")
            self.path.write_text('{"receipts":[]}')
            self.assertTrue(study.snapshot(panel=link)["panel_error"])
