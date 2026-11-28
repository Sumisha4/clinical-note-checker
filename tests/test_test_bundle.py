"""The test bundle carries no labels or real ids, and unpack maps scores back exactly."""
import json
import zipfile

import pytest

from notecheck import test_bundle as tb
from notecheck.baselines.common import read_jsonl
from notecheck.baselines.common import test_set_paths as paths_of


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    d = tmp_path_factory.mktemp("bundle")
    counts = tb.pack(d / "inputs.zip", d / "key.json")
    return d, counts


def test_bundle_has_no_answer_key(packed):
    d, counts = packed
    assert counts == {"e1": 2072, "e2": 4922, "e3": 4497}
    with zipfile.ZipFile(d / "inputs.zip") as z:
        names = z.namelist()
        assert "notecheck/baselines/run.py" in names
        for name in ("e1", "e2", "e3"):
            for path in paths_of(name):
                arc = str(path.relative_to(tb.ROOT))
                rows = [json.loads(x) for x in z.read(arc).decode().splitlines()]
                allowed = tb.FIELDS["statements" if "statements" in path.name else "transcripts"]
                assert all(set(r) == set(allowed) for r in rows)
                text = z.read(arc).decode()
                assert "D2N" not in text and "-t\"" not in text and "~" not in text.split('"turns"')[0]


def test_unpack_round_trip_and_refusals(packed, tmp_path):
    d, _ = packed
    key = json.loads((d / "key.json").read_text())["e1"]
    coded = tmp_path / "coded.jsonl"
    coded.write_text("".join(json.dumps({"id": c, "score": 0.5}) + "\n" for c in key))
    out = tmp_path / "real.jsonl"
    assert tb.unpack("e1", coded, out, d / "key.json") == 2072
    assert [r["id"] for r in read_jsonl(out)] == [s["id"] for s in read_jsonl(paths_of("e1")[0])]
    with pytest.raises(SystemExit):
        tb.unpack("e1", coded, out, d / "key.json")                  # never overwrite a score file
    short = tmp_path / "short.jsonl"
    short.write_text("".join(json.dumps({"id": c, "score": 0.5}) + "\n" for c in list(key)[:-1]))
    with pytest.raises(ValueError, match="unscored"):
        tb.unpack("e1", short, tmp_path / "x.jsonl", d / "key.json")
