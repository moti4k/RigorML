"""Catch outdated screenshots, nested SVG labels and stale offline templates."""
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import unittest
from xml.etree import ElementTree

from scripts.generate_chart import generate_svg

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "assets"
RENDER = "Regenerate previews with node scripts/render-previews.mjs"


class BrandTests(unittest.TestCase):
    def test_raster_sources_and_outputs(self):
        manifest = json.loads((ASSETS / "previews.json").read_text())
        screenshots = {p.relative_to(ROOT).as_posix() for p in ASSETS.glob("*.png")}
        self.assertEqual(set(manifest), screenshots | {".claude-plugin/icon.png"})
        for name, info in manifest.items():
            with self.subTest(path=name):
                data = (ROOT / name).read_bytes()
                self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
                self.assertEqual(struct.unpack(">II", data[16:24]), (info["width"], info["height"]))
                self.assertEqual(sha256(data).hexdigest(), info["sha256"], RENDER)
                self.assertTrue(info["sources"])
                for source, digest in info["sources"].items():
                    self.assertEqual(sha256((ROOT / source).read_bytes()).hexdigest(), digest, RENDER)

    def test_visible_names_and_archived_chart(self):
        self.assertEqual((ASSETS / "results-chart.svg").read_text(), generate_svg())
        for svg in ASSETS.glob("*.svg"):
            with self.subTest(artwork=svg.name):
                root = ElementTree.parse(svg).getroot()
                # Wordmarks can span multiple colour runs inside a text node.
                labels = ["".join(node.itertext()) for node in root.iter()
                          if node.tag.rsplit("}", 1)[-1] in {"title", "text", "desc"}]
                self.assertTrue(any("RigorML" in label for label in labels))
                self.assertNotRegex(" ".join(labels), r"(?i)super\s*ml")
        for path in [*ROOT.glob("README*.md"), ROOT / "BENCHMARKS.md"]:
            self.assertNotRegex(path.read_text(), r"(?i)superml")

    def test_portable_report_marks(self):
        mark = (ASSETS / "icon.svg").read_text().split("<rect", 1)[1].split("</svg>", 1)[0].rstrip()
        paths = [*ROOT.glob("benchmarks/release/*.html"), *ROOT.glob("ml_system/*/*.html"),
                 ROOT / "benchmarks/campaign/solutions/explorer.html"]
        for path in paths:
            with self.subTest(template=path.name):
                html = path.read_text()
                self.assertNotRegex(html, "(?i)superml")
                self.assertIn("RigorML", html)
                self.assertTrue("<rect" + re.sub(r">\s+<", "><", mark) in html, "Refresh the inline icon")
