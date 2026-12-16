"""Compare GitHub source downloads to an independently pinned local Git tree."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import stat
import subprocess
import tarfile
import zipfile


def require(ok, message):
    if not ok:
        raise ValueError(message)


def git(*args):
    return subprocess.check_output(["git", *args])


def tree(commit):
    require(re.fullmatch("[0-9a-f]{40}", commit), "Expected full commit ID")
    require(git("cat-file", "-t", commit).strip() == b"commit", "Expected a commit")
    files = {}
    for entry in git("ls-tree", "-rzl", "--full-tree", commit).split(b"\0"):
        if not entry:
            continue
        header, name = entry.split(b"\t", 1)
        mode, kind, oid, size = header.split()
        require(kind == b"blob" and mode in (b"100644", b"100755"), "Unexpected tree mode")
        files[name.decode()] = (mode == b"100755", int(size), oid.decode())
    require(files, "Empty revision")
    return files


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def members(archive):
    if isinstance(archive, zipfile.ZipFile):
        for item in archive.infolist():
            mode = item.external_attr >> 16
            isdir = item.is_dir()
            require(item.orig_filename == item.filename, "Invalid ZIP path")
            require(stat.S_IFMT(mode) in (0, stat.S_IFDIR if isdir else stat.S_IFREG),
                    "Unexpected ZIP member type")
            yield item.filename, isdir, mode, item.file_size, item
    else:
        for item in archive:
            require(item.isdir() or item.isreg(), "Unexpected tar member type")
            yield item.name, item.isdir(), item.mode, item.size, item


def verify(path, commit, files, prefix, *, zipped):
    directories = {""}
    for name in files:
        directories.update(str(p) for p in Path(name).parents if str(p) != ".")
    directories = {p.replace("\\", "/") for p in directories}
    seen = set()
    with (zipfile.ZipFile(path) if zipped else tarfile.open(path, "r:gz")) as archive:
        revision = archive.comment.decode() if zipped else archive.pax_headers.get("comment")
        require(revision == commit, "Wrong archive revision")
        for raw, folder, mode, size, item in members(archive):
            name = raw.removesuffix("/") if folder else raw
            require(name == prefix or name.startswith(prefix + "/"), "Wrong root")
            rel = name[len(prefix) + 1:]
            require("\\" not in name and rel not in seen, f"Bad or repeated path {name}")
            seen.add(rel)
            if folder:
                require(rel in directories and size == 0, f"Unexpected directory {name}")
                continue
            require(rel in files, f"Unexpected file {name}")
            executable, length, oid = files[rel]
            require(bool(mode & 0o111) == executable and size == length, f"Mode or size {name}")
            h = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
            with (archive.open(item) if zipped else archive.extractfile(item)) as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            require(h.hexdigest() == oid, f"Content mismatch {name}")
    require(files.keys() <= seen, "Missing source files")
    return digest(path)


def release(commit, tag, assets, rebuilt):
    require(re.fullmatch(r"v\d+\.\d+\.\d+", tag), "Expected a stable version")
    ref = f"refs/tags/{tag}^{{commit}}"
    require(git("rev-parse", "--verify", ref).decode().strip() == commit, "Wrong tag")
    for path in (".claude-plugin/plugin.json", ".cursor-plugin/plugin.json",
                 "gemini-extension.json", ".claude-plugin/marketplace.json"):
        record = json.loads(git("show", f"{commit}:{path}"))
        if "plugins" in record:
            record, = record["plugins"]
        require(record["version"] == tag[1:], f"Wrong version in {path}")
    return studio(assets, rebuilt)


def studio(assets, rebuilt):
    name = "RigorML-Studio.html"
    require({p.name for p in assets.iterdir()} == {name, "SHA256SUMS"}, "Unexpected asset set")
    expected = digest(rebuilt)
    require((assets / "SHA256SUMS").read_bytes().splitlines() ==
            [f"{expected}  {name}".encode()], "Wrong checksum list")
    require(digest(assets / name) == expected, "Studio differs from rebuild")
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--tar", type=Path, required=True)
    parser.add_argument("--tag")
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--rebuilt", type=Path)
    a = parser.parse_args()
    if not (bool(a.tag) == bool(a.assets) == bool(a.rebuilt)):
        parser.error("Pass --tag, --assets and --rebuilt together")
    files = tree(a.commit)
    result = dict(commit=a.commit, files=len(files), executables=sum(v[0] for v in files.values()))
    if a.tag:
        result.update(tag=a.tag, studio=release(a.commit, a.tag, a.assets, a.rebuilt))
    prefix = "RigorML-" + (a.tag[1:] if a.tag else a.commit)
    for fmt in ("zip", "tar"):
        result[fmt] = verify(getattr(a, fmt), a.commit, files, prefix, zipped=fmt == "zip")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
