"""Metadata updates keep distinct evidence linked without multiplying witnesses."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from ml_system.auto import catalog as c


def mention(text="base", url="https://example.org/post#L20"):
    return dict(id="one", kind="mention", source=url, locator=[20, "abc"], text=text)


class Ledger(unittest.TestCase):
    def test_multiple_claims_one_document(self):
        a, b = (
            c.entry(mention()),
            c.entry(mention("counterexample", "https://example.org/post#L28")),
        )
        snapshot = c.assemble([("one", a), ("one", a), ("two", b)])
        self.assertEqual(c.summary(snapshot)["entries"], 2)
        self.assertEqual(c.summary(snapshot)["distinct_sources"], 1)
        with self.assertRaises(ValueError):
            c.assemble([("one", a), ("one", b)])

    def test_metadata_change_is_distinct_from_content(self):
        r = mention()
        a = c.assemble([("a", c.entry(r)), ("b", c.entry(r))])
        b = c.assemble([("a", c.entry(r, rights="MIT")), ("c", c.entry(r))])
        self.assertFalse(c.changes(a, a, c.digest(a))["events"])
        change = c.changes(a, b, c.digest(a))
        self.assertEqual(change["counts"], dict(add=1, remove=1, change=1))
        self.assertEqual(change["events"][0]["fields"], ["rights"])
        with self.assertRaises(ValueError):
            c.changes(b, a, c.digest(a))

    def test_version_identity_and_scoped_hash(self):
        def url(ch):
            return "https://github.com/Test/Org/blob/" + ch * 40 + "/file.py"

        a, b = [c.entry(mention(url=url(x))) for x in "ab"]
        self.assertEqual(a["source"], b["source"])
        self.assertNotEqual(a["version"], b["version"])
        with TemporaryDirectory() as d:
            base = Path(d)
            folder = base / "benchmarks"
            folder.mkdir()
            (base / "outside.json").write_text("private")
            self.assertIsNone(c.reference("benchmarks/../outside.json", base)[1])
            (folder / "test.json").write_text("a")
            first = c.reference("benchmarks/test.json", base)
            (folder / "test.json").write_text("b")
            self.assertNotEqual(first, c.reference("benchmarks/test.json", base))

    def test_unknown_stays_unknown(self):
        r = dict(
            license="unknown", license_check=dict(scope="repository", status="404")
        )
        self.assertEqual(c.repo_note(r), ["unknown", None, None])
        with self.assertRaises(ValueError):
            c.repo_note(dict(r, license="MIT"))

    def test_duplicate_notebooks_and_reprints(self):
        a, b = [
            c.entry(
                dict(
                    id="n",
                    source=x,
                    kind="notebook",
                    normalized_sha256="same",
                    source_sha256=x,
                )
            )
            for x in ("first", "second")
        ]
        self.assertEqual(a["source"], b["source"])
        self.assertNotEqual(a["version"], b["version"])
        self.assertEqual(
            c.reference("https://arxiv.org/abs/1910.13051", None)[0],
            c.reference("https://arxiv.org/pdf/1910.13051v3.pdf", None)[0],
        )

    def test_merge_requires_same_mechanism_and_revision(self):
        from ml_system.methods import cards

        row = next(r for r in cards() if r["kind"] == "source")
        view = dict(
            id="implementation:" + row["id"],
            text=row["mechanism"],
            source=row["url"],
            title=row["title"],
        )
        self.assertEqual(c.implementation(row, view)["group"], "implementation")
        for changed in (
            dict(text="different"),
            dict(source="https://example.com/another"),
        ):
            with self.assertRaises(ValueError):
                c.implementation(row, {**view, **changed})

    def test_license_evidence_is_tied_to_commit(self):
        import base64
        import hashlib
        from benchmarks.system.auto.source_review import check_source

        def blob(name, body):
            code = hashlib.sha1(
                b"blob " + str(len(body)).encode() + b"\0" + body
            ).hexdigest()
            return dict(content=base64.b64encode(body).decode(), sha=code, path=name)

        implementation = blob("test.py", b"sample")
        notice = blob("LICENSE", b"terms")
        notice["license"] = {"spdx_id": "MIT"}
        card = dict(
            repo="lab/project",
            path="test.py",
            commit="a" * 40,
            sha256=hashlib.sha256(b"sample").hexdigest(),
            license="MIT",
            license_check=dict(
                scope="repository",
                status="observed",
                path="LICENSE",
                blob=notice["sha"],
                sha256=hashlib.sha256(b"terms").hexdigest(),
            ),
        )

        def request(url):
            self.assertTrue(url.endswith("?ref=" + card["commit"]))
            return notice if "/license?" in url else implementation

        self.assertEqual(check_source(card, request), "match")
        notice["license"] = {"spdx_id": "NOASSERTION"}
        self.assertEqual(check_source(card, request), "changed")
        implementation["sha"] = "0" * 40
        with self.assertRaises(ValueError):
            check_source(card, request)

    def test_program_version_conflict_and_repeated_observations(self):
        from ml_system.auto.programs import audit

        class Index:
            rows = [["a" * 16]]
            source = dict(version=11, sha256="b" * 64)

            def _get(self, i):
                return dict(
                    id=self.rows[i][0],
                    code_sha256="a" * 64,
                    canonical=self.source,
                    matches=[self.other],
                    edges=[],
                )

        idx = Index()
        idx.other = idx.source.copy()
        summary = audit(idx)
        self.assertEqual(summary["programs"], 1)
        self.assertEqual(summary["distinct_versions"], 1)
        self.assertEqual(summary["source_records"], 2)
        self.assertEqual(summary["repeated_records"], 1)
        idx.other["sha256"] = "c" * 64
        with self.assertRaises(ValueError):
            audit(idx)

    def test_unclassified_file_changes_remain_visible(self):
        from ml_system.methods import cards

        old = next(c for c in cards() if c.get("license") == "NOASSERTION")
        a = c.implementation(old)
        b = c.implementation(
            dict(old, license_check=dict(old["license_check"], sha256="0" * 64))
        )
        self.assertNotEqual(a["content"], b["content"])
        self.assertIsNone(b["rights"])
