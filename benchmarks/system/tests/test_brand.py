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
        icon = (ASSETS / "icon.svg").read_text()
        view_box = ElementTree.fromstring(icon).attrib["viewBox"]
        drawing = icon[icon.index("<rect"):icon.index("</svg>")].strip()
        mark = re.sub(r">\s+<", "><", drawing)
        paths = [*ROOT.glob("benchmarks/release/*.html"), *ROOT.glob("ml_system/*/*.html"),
                 ROOT / "benchmarks/campaign/solutions/explorer.html"]
        for path in paths:
            with self.subTest(template=path.name):
                html = path.read_text()
                self.assertNotRegex(html, "(?i)superml")
                self.assertIn("RigorML", html)
                icons = re.findall(r'<svg class="rigor-mark"[^>]*>.*?</svg>', html, re.S)
                self.assertEqual(len(icons), 1)
                self.assertEqual(ElementTree.fromstring(icons[0]).attrib["viewBox"], view_box)
                self.assertTrue(icons[0].endswith(">" + mark + "</svg>"), RENDER)

    def test_examples_are_distinct(self):
        examples = {"model-diagnostics": "ml_system/deep_eda/view.html",
                    "feature-selection": "benchmarks/release/deep_eda.html",
                    "model-comparison": "benchmarks/release/arena.html",
                    "competition-solutions": "benchmarks/campaign/solutions/explorer.html"}
        titles = set()
        for slug, path in examples.items():
            html = (ROOT / path).read_text()
            titles.add(re.search(r"<title>(.*?)</title>", html).group(1).split(" · ")[0])
            for name in ("README.md", "README.ru.md"):
                page = (ROOT / name).read_text().split("## ", 2)[1]
                self.assertEqual(page.count(f"/RigorML-{slug}.html"), 1, (name, slug))
        self.assertEqual(len(titles), len(examples))
