import json

from notecheck import write_notes


class FakeWriter:
    name = "fake-model"

    def __init__(self):
        self.calls = 0

    def write(self, transcript):
        self.calls += 1
        return None if self.calls == 2 else f"CHIEF COMPLAINT\nNote {self.calls}."


def test_run_writes_resumes_and_skips_declined(tmp_path):
    out = tmp_path / "notes.jsonl"
    w = FakeWriter()
    assert write_notes.run(w, out, limit=3) == 2          # the second transcript returns nothing
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert {r["model"] for r in rows} == {"fake-model"}
    assert set(rows[0]) == {"visit_id", "set", "model", "note"}
    first = write_notes.transcripts()[:3]
    assert [r["visit_id"] for r in rows] == [first[0]["visit_id"], first[2]["visit_id"]]

    w2 = FakeWriter()                                     # a rerun only writes the missing note
    assert write_notes.run(w2, out, limit=3) == 1 and w2.calls == 1
    assert len(out.read_text().splitlines()) == 3


def test_transcripts_cover_e1_and_e2():
    ts = write_notes.transcripts()
    assert len(ts) == 111 and len({t["visit_id"] for t in ts}) == 111
