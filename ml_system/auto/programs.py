"""Audit notebook coverage separately from searchable observations."""

import hashlib
from collections import Counter
import re
from .catalog import digest


def audit(index):
    counts = Counter(
        programs=0,
        with_edges=0,
        source_records=0,
        with_version=0,
        with_byte_hash=0,
        with_license_hint=0,
        repeated_records=0,
    )
    normalized = set()
    versions = {}
    manifest = hashlib.sha256()
    for i, summary in enumerate(index.rows):
        row = index._get(i)
        code = row["code_sha256"]
        if (
            row["id"] != summary[0]
            or not re.fullmatch("[a-f0-9]{64}", code)
            or not code.startswith(row["id"])
            or code in normalized
        ):
            raise ValueError("Invalid or repeated normalized program")
        normalized.add(code)
        counts["programs"] += 1
        counts["with_edges"] += bool(row["edges"])
        sources = []
        for r in [row["canonical"], *row["matches"]]:
            version = r.get("version")
            sha = r.get("sha256")
            rights = r.get("license")
            counts["source_records"] += 1
            counts["with_version"] += bool(version)
            counts["with_byte_hash"] += bool(sha and re.fullmatch("[a-f0-9]{64}", sha))
            counts["with_license_hint"] += bool(
                rights and rights not in ("unknown", "NOASSERTION")
            )
            if version:
                key = str(version)
                if key in versions:
                    counts["repeated_records"] += 1
                    if versions[key] != (sha, code):
                        raise ValueError(
                            "One notebook version maps to conflicting source records"
                        )
                versions[key] = (sha, code)
            sources.append(digest([version, sha, rights]))
        manifest.update(bytes.fromhex(digest([code, sorted(sources)])))
    return dict(
        counts, distinct_versions=len(versions), fingerprint=manifest.hexdigest()
    )
