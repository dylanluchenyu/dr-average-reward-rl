#!/usr/bin/env python3
"""Verify that the frozen production inputs still match freeze_manifest.json.

This script is read-only.  It intentionally excludes files created under audit/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


AUDIT_DIR = Path(__file__).resolve().parent
WORKSPACE = AUDIT_DIR.parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=AUDIT_DIR / "freeze_manifest.json")
    parser.add_argument(
        "--scope", choices=("all", "experiment", "manuscript"), default="all",
        help="verify every frozen file, only workspace experiment files, or only external manuscript files",
    )
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    failures: list[dict[str, str]] = []
    checked: list[dict[str, str]] = []
    for name, expected in manifest["sha256"].items():
        named_path = Path(name)
        is_manuscript = named_path.is_absolute()
        if args.scope == "experiment" and is_manuscript:
            continue
        if args.scope == "manuscript" and not is_manuscript:
            continue
        path = named_path if is_manuscript else WORKSPACE / named_path
        if not path.is_file():
            failures.append({"path": str(path), "reason": "missing", "expected": expected})
            continue
        actual = sha256(path)
        item = {"path": str(path), "expected": expected, "actual": actual}
        checked.append(item)
        if actual != expected:
            failures.append({**item, "reason": "sha256 mismatch"})

    head = None
    if args.scope in {"all", "experiment"}:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=WORKSPACE, check=True,
            text=True, stdout=subprocess.PIPE,
        ).stdout.strip()
        expected_head = manifest["experiment_repository"]["head"]
        if head != expected_head:
            failures.append({"path": str(WORKSPACE), "reason": "HEAD mismatch", "expected": expected_head, "actual": head})

    result = {
        "manifest": str(args.manifest.resolve()),
        "scope": args.scope,
        "files_checked": len(checked),
        "head": head,
        "ok": not failures,
        "failures": failures,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
