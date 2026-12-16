"""Source and release receipts must reject repacked or substituted files."""

import hashlib
import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile

from benchmarks.release.distribution import release, studio, verify


class Distribution(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.commit = "d" * 40
        self.files = {"run": (True, 2, hashlib.sha1(b"blob 2\0LF", usedforsecurity=False).hexdigest())}

    def archive(self, zipped, name="repo/run", content=b"LF", mode=0o100755, repeat=1):
        path = self.root / "archive"
        if zipped:
            with zipfile.ZipFile(path, "w") as z, warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                z.comment = self.commit.encode()
                for _ in range(repeat):
                    f = zipfile.ZipInfo(name)
                    f.external_attr = mode << 16
                    z.writestr(f, content)
        else:
            with tarfile.open(path, "w:gz", pax_headers={"comment": self.commit}) as tar:
                root = tarfile.TarInfo("repo/")
                root.type = tarfile.DIRTYPE
                tar.addfile(root)
                for _ in range(repeat):
                    f = tarfile.TarInfo(name)
                    f.mode = mode & 0o777
                    f.size = len(content)
                    if mode == 0o120777:
                        f.type = tarfile.SYMTYPE
                    tar.addfile(f, io.BytesIO(content))
        return path

    def test_both_formats(self):
        for zipped in (False, True):
            path = self.archive(zipped)
            self.assertEqual(len(verify(path, self.commit, self.files, "repo", zipped=zipped)), 64)
            with self.assertRaises(ValueError):
                verify(path, "0" * 40, self.files, "repo", zipped=zipped)
            for change in (dict(mode=0o100644), dict(mode=0o120777),
                           dict(name="repo/../run"), dict(name="repo/other"),
                           dict(content=b"xx"), dict(repeat=0), dict(repeat=2)):
                with self.subTest(zipped=zipped, change=change), self.assertRaises(ValueError):
                    verify(self.archive(zipped, **change), self.commit, self.files, "repo", zipped=zipped)

    def test_rebuilt_asset_and_exact_inventory(self):
        assets = self.root / "assets"
        assets.mkdir()
        html = assets / "RigorML-Studio.html"
        html.write_bytes(b"fresh")
        rebuilt = self.root / "index.html"
        rebuilt.write_bytes(html.read_bytes())
        sums = assets / "SHA256SUMS"
        sums.write_bytes(b"stale")
        with self.assertRaises(ValueError):
            studio(assets, rebuilt)
        expected = hashlib.sha256(b"fresh").hexdigest()
        sums.write_bytes(f"{expected}  {html.name}\n".encode())
        self.assertEqual(studio(assets, rebuilt), expected)
        with patch("benchmarks.release.distribution.git", side_effect=[
                self.commit.encode(), b'{"version":"1.0.1"}']):
            with self.assertRaisesRegex(ValueError, "version"):
                release(self.commit, "v1.0.0", assets, rebuilt)
        html.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "differs"):
            studio(assets, rebuilt)
        (assets / "private.txt").touch()
        with self.assertRaisesRegex(ValueError, "asset set"):
            studio(assets, rebuilt)
