"""SHA-256 manifest verification for frozen experiment artifacts."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class ManifestIssue:
    file: str
    reason: str
    expected: str
    actual: str


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute hex-encoded SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(
    manifest_path: Path,
    base_dir: Path,
    *,
    include_prefixes: Iterable[str] | None = None,
) -> tuple[int, list[ManifestIssue]]:
    """Verify byte sizes and SHA-256 hashes listed in a CSV manifest.

    Returns ``(checked_count, issues)`` where an empty ``issues`` list means
    every checked artifact matches the recorded digest and byte length.
    """
    prefixes = tuple(include_prefixes) if include_prefixes is not None else None
    checked = 0
    issues: list[ManifestIssue] = []

    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rel_path = row["file"].strip()
            if prefixes is not None and not rel_path.startswith(prefixes):
                continue

            checked += 1
            target = base_dir / rel_path
            if not target.is_file():
                issues.append(ManifestIssue(rel_path, "missing", row["sha256"], ""))
                continue

            actual_bytes = target.stat().st_size
            expected_bytes = int(row["bytes"])
            if actual_bytes != expected_bytes:
                issues.append(
                    ManifestIssue(
                        rel_path, "size_mismatch", str(expected_bytes), str(actual_bytes)
                    )
                )
                continue

            actual_hash = sha256_file(target)
            expected_hash = row["sha256"].strip().lower()
            if actual_hash != expected_hash:
                issues.append(
                    ManifestIssue(rel_path, "sha256_mismatch", expected_hash, actual_hash)
                )

    return checked, issues
