import json
import threading
from types import SimpleNamespace as NS

import pytest

from notecheck.baselines import claude_batch, prompted


def _message(text, refusal=False):
    usage = NS(input_tokens=10, cache_creation_input_tokens=0, cache_read_input_tokens=90, output_tokens=5)
    return NS(usage=usage, stop_reason="refusal" if refusal else "end_turn",
              content=[NS(type="text", text=text)])


class FakeBatches:
    """Answers by statement text: 'bad' never rates, 'flaky' rates only when asked again."""

    def __init__(self):
        self.store, self.created = {}, []

    def create(self, requests):
        bid = f"b{len(self.store)}"
        self.store[bid] = list(requests)
        self.created.append(len(requests))
        return NS(id=bid)

    def retrieve(self, bid):
        n = len(self.store[bid])
        return NS(processing_status="ended", request_counts=NS(succeeded=n, errored=0, canceled=0,
                                                               expired=0, processing=0))

    def results(self, bid):
        for r in self.store[bid]:
            st = r["params"]["messages"][0]["content"][1]["text"]
            rnd = int(r["custom_id"].split("-")[0][1:])
            if "bad" in st:
                yield NS(custom_id=r["custom_id"], result=NS(type="succeeded", message=_message("no idea")))
            elif "flaky" in st and rnd == 0:
                yield NS(custom_id=r["custom_id"], result=NS(type="errored"))
            else:
                yield NS(custom_id=r["custom_id"], result=NS(type="succeeded", message=_message("RATING: 40")))


def backend():
    b = object.__new__(prompted.ClaudeBackend)
    b.model, b.effort, b.max_tokens, b.name = "claude-sonnet-5-5", "high", 16000, "claude-sonnet-5-5@high"
    b._lock, b.parallel = threading.Lock(), 1
    b.usage = {"requests": 0, "input": 0, "cache_write": 0, "cache_read": 0, "output": 0}
    b.client = NS(messages=NS(batches=FakeBatches()))
    return b


VISITS = [{"visit_id": "V1", "transcript": "[1] doctor: hello", "statements": [
    {"id": "S-1~a", "statement": "The patient is well."},
    {"id": "S-2~a", "statement": "The patient is flaky today."}]}]


def test_batch_run_scores_retries_and_resumes(tmp_path):
    out, b = tmp_path / "not_yet" / "claude.jsonl", backend()     # the folder is created
    assert claude_batch.run(b, "v2", VISITS, out, poll=0) == 2
    rows = {r["id"]: r for r in map(json.loads, out.read_text().splitlines())}
    assert rows["S-1~a"]["ratings"] == [40] * 5 and rows["S-1~a"]["score"] == 40
    assert rows["S-2~a"]["ratings"] == [40] * 5                   # errored in round 0, asked again in round 1
    assert b.client.messages.batches.created == [10, 5]
    assert b.usage["requests"] == 10                              # only replies are billed
    state = json.loads(claude_batch.state_path(out).read_text())
    assert [r["collected"] for r in state["rounds"]] == [True, True]
    # a resumed run sends nothing again
    assert claude_batch.run(b, "v2", VISITS, out, poll=0) == 0
    assert b.client.messages.batches.created == [10, 5]


def test_requests_are_those_of_a_direct_run():
    b = backend()
    p = b.params("[1] doctor: hello", "The patient is well.", "v2")
    assert p["model"] == "claude-sonnet-5-5" and p["output_config"] == {"effort": "high"}
    assert p["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}


def test_a_statement_never_rated_is_reported(tmp_path):
    visits = [{"visit_id": "V1", "transcript": "t", "statements": [{"id": "S-3", "statement": "bad one"}]}]
    with pytest.raises(RuntimeError, match="no usable rating"):
        claude_batch.run(backend(), "v2", visits, tmp_path / "o.jsonl", poll=0)
