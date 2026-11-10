"""Rebuild E1 and E2 from the raw sources and write (or check) the frozen manifest.

    python -m notecheck.freeze            # rebuild, then check against MANIFEST.json
    python -m notecheck.freeze --write    # rebuild and (re)write MANIFEST.json

--write is for the initial freeze only. After any checker has been run on a test
set the answer keys must not change (plan section 5, protocol).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

from . import build_e1, build_e2
from .evaluate import EVAL, MANIFEST, ROOT, sha256

FILES = ("e1_statements.jsonl", "e1_transcripts.jsonl", "e2_statements.jsonl", "e2_transcripts.jsonl",
         "aci_splits.json")
SOURCES = ("aci-bench", "acibench-hallucination-annotations", "primock57")


def _commit(name: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT / "data/raw" / name), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    stats = {"E1": build_e1.build(), "E2": build_e2.build()}
    current = {
        "sources": {s: _commit(s) for s in SOURCES},
        "files": {f: {"sha256": sha256(EVAL / f)} for f in FILES},
        "counts": stats,
    }
    if a.write:
        MANIFEST.write_text(json.dumps(current, indent=2) + "\n")
        print(f"wrote {MANIFEST.relative_to(ROOT)}")
        return
    frozen = json.loads(MANIFEST.read_text())
    bad = [f for f in FILES if frozen["files"][f]["sha256"] != current["files"][f]["sha256"]]
    if bad or frozen["counts"] != current["counts"]:
        print("MISMATCH with the frozen answer keys:", bad or "counts differ")
        sys.exit(1)
    print("rebuilt E1 and E2 match the frozen manifest")


if __name__ == "__main__":
    main()
