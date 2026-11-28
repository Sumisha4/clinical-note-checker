"""Test sets for a GPU host without repository access (a private Kaggle or Colab dataset), with no
answer key in what leaves this machine.

    python -m notecheck.test_bundle pack                    # -> runs/test_inputs.zip, runs/test_bundle_key.json
    python -m notecheck.test_bundle unpack --set e3 --scores qwen_e3.jsonl --out results/test/qwen_e3.jsonl

pack writes the code and E1, E2 and E3 at their repository paths, so ``run --test-set e1|e2|e3``
works there unchanged. Statements keep only id, set, visit_id and statement; transcripts keep only
visit_id, set and turns. Ids are replaced by random codes and the statements shuffled, since the
ids themselves carry labels (E3's "~negation1-t" is a planted error, "-c1" a control). The key that
maps codes back stays in runs/ (git-ignored) and is never packed.

unpack maps a score file from the host back to the real ids, checks that every statement of the set
is scored exactly once, and refuses to overwrite a score file of record.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import secrets
import sys
import zipfile
from pathlib import Path

from .baselines.common import TEST_SETS, read_jsonl, test_set_paths

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "runs/test_inputs.zip"
KEY = ROOT / "runs/test_bundle_key.json"
FIELDS = {"statements": ("id", "set", "visit_id", "statement"), "transcripts": ("visit_id", "set", "turns")}


def _code(salt: str, kind: str, real: str) -> str:
    return kind + hashlib.sha256(f"{salt}|{real}".encode()).hexdigest()[:16]


def pack(zip_path: Path = ZIP, key_path: Path = KEY) -> dict:
    salt = secrets.token_hex(16)
    key: dict[str, dict[str, str]] = {}
    files: dict[str, str] = {}
    for name in TEST_SETS:
        st_path, tr_path = test_set_paths(name)
        st, tr = read_jsonl(st_path), read_jsonl(tr_path)
        vmap = {t["visit_id"]: _code(salt, "v", t["visit_id"]) for t in tr}
        smap = {s["id"]: _code(salt, "s", s["id"]) for s in st}
        if len(set(vmap.values())) != len(vmap) or len(set(smap.values())) != len(smap):
            raise RuntimeError("code collision; pack again")
        out_st = [{"id": smap[s["id"]], "set": s["set"], "visit_id": vmap[s["visit_id"]], "statement": s["statement"]}
                  for s in st]
        out_tr = [{"visit_id": vmap[t["visit_id"]], "set": t["set"], "turns": t["turns"]} for t in tr]
        rng = random.Random(secrets.randbits(64))
        rng.shuffle(out_st)
        rng.shuffle(out_tr)
        for path, rows in ((st_path, out_st), (tr_path, out_tr)):
            files[str(path.relative_to(ROOT))] = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        key[name] = {code: real for real, code in smap.items()}
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((ROOT / "notecheck").rglob("*.py")):
            z.write(p, p.relative_to(ROOT))
        z.write(ROOT / "requirements.txt", "requirements.txt")
        for arc, text in files.items():
            z.writestr(arc, text)
    key_path.write_text(json.dumps(key) + "\n")
    return {name: len(key[name]) for name in key}


def unpack(name: str, scores: Path, out: Path, key_path: Path = KEY) -> int:
    if out.exists():
        sys.exit(f"{out} exists: each test set is run once per system")
    key = json.loads(key_path.read_text())[name]
    rows = read_jsonl(scores)
    real_ids = [s["id"] for s in read_jsonl(test_set_paths(name)[0])]
    got: dict[str, dict] = {}
    for r in rows:
        if r["id"] not in key:
            raise ValueError(f"{r['id']} is not a code of {name} in {key_path}")
        real = key[r["id"]]
        if real in got:
            raise ValueError(f"{real} scored twice")
        got[real] = {**r, "id": real}
    missing = [i for i in real_ids if i not in got]
    if missing:
        raise ValueError(f"{len(missing)} statements of {name} unscored, e.g. {missing[0]}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for i in real_ids:                                    # in the order of the real statements file
            f.write(json.dumps(got[i], ensure_ascii=False) + "\n")
    return len(real_ids)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pack")
    u = sub.add_parser("unpack")
    u.add_argument("--set", required=True, choices=TEST_SETS)
    u.add_argument("--scores", required=True, help="score file written on the GPU host")
    u.add_argument("--out", required=True, help="score file of record, e.g. results/test/qwen_e3.jsonl")
    a = ap.parse_args()
    if a.cmd == "pack":
        if KEY.exists():
            sys.exit(f"{KEY} exists: score files from the last bundle need it. Unpack those first, then move it away")
        print(json.dumps(pack(), indent=1), f"\n-> {ZIP}\nkey (keep, never upload): {KEY}")
    else:
        print(f"wrote {unpack(a.set, Path(a.scores), Path(a.out))} scores to {a.out}")


if __name__ == "__main__":
    main()
