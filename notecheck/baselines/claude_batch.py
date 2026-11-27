"""Claude through the Message Batches API: the same requests as a direct run, at half the price.

Every request is built by ``ClaudeBackend.params``, so model, effort, system prompt, cached
transcript prefix and statement block are those of a direct run; only the delivery differs.
A rating is the mean of five sampled replies, and a sample with no usable rating is asked
again up to ``MAX_EXTRA_TRIES`` times, as in ``PromptedScorer``: each retry round is a new batch.

The batch ids and the replies collected so far are kept in a state file beside the score file,
so a stopped run picks up where it was (``--resume``): submitted batches are not sent twice.
The score file is written once all rounds are done.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import prompts
from .prompted import MAX_EXTRA_TRIES, N_SAMPLES

MAX_BATCH_BYTES = 120_000_000       # the API takes up to 256 MB and 100,000 requests per batch
MAX_BATCH_REQUESTS = 50_000


def state_path(out_path: str | Path) -> Path:
    out_path = Path(out_path)
    return out_path.with_name(out_path.stem + "_batch.json")


def _load(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"rounds": [], "replies": {}}


def _save(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    tmp.replace(path)


def _chunks(requests: list[dict]):
    """Requests split into batches under the API's size limits, in order (a visit's requests together)."""
    chunk, size = [], 0
    for r in requests:
        n = len(json.dumps(r))
        if chunk and (size + n > MAX_BATCH_BYTES or len(chunk) >= MAX_BATCH_REQUESTS):
            yield chunk
            chunk, size = [], 0
        chunk.append(r)
        size += n
    if chunk:
        yield chunk


def _wait(client, batch_ids: list[str], poll: float) -> None:
    while True:
        bs = [client.messages.batches.retrieve(b) for b in batch_ids]
        done = sum(b.request_counts.succeeded + b.request_counts.errored + b.request_counts.canceled
                   + b.request_counts.expired for b in bs)
        total = done + sum(b.request_counts.processing for b in bs)
        if all(b.processing_status == "ended" for b in bs):
            return
        print(f"batches: {done} of {total} requests done; next check in {poll:.0f} s", flush=True)
        time.sleep(poll)


def run(backend, prompt: str, visits: list[dict], out_path: str | Path, n_samples: int = N_SAMPLES,
        poll: float = 60.0) -> int:
    """Score every statement not yet in ``out_path`` through message batches; returns how many were written."""
    out_path, spath = Path(out_path), state_path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)   # before any batch is sent, so its id can be saved
    done = set()
    if out_path.exists():
        done = {json.loads(line)["id"] for line in out_path.read_text().splitlines() if line.strip()}
    state = _load(spath)
    lookup = {s["id"]: (s["id"], s["statement"], v["transcript"]) for v in visits for s in v["statements"]}
    if "ids" not in state:                              # fixed at the first submission: custom ids index it
        state["ids"] = [i for i in lookup if i not in done]
    items = [lookup[i] for i in state["ids"]]
    if not items:
        return 0
    replies: dict[str, list] = state["replies"]          # str(item index) -> replies so far (None = declined)
    client = backend.client
    for rnd in range(1 + MAX_EXTRA_TRIES):
        if rnd < len(state["rounds"]):
            r = state["rounds"][rnd]
        else:                                           # a new round: what still lacks a rating
            reqs = []
            for i, (_, st, tr) in enumerate(items):
                have = sum(prompts.parse_rating(x or "") is not None for x in replies.get(str(i), []))
                for k in range(n_samples - have):
                    reqs.append({"custom_id": f"r{rnd}-i{i}-k{k}", "params": backend.params(tr, st, prompt)})
            if not reqs:
                break
            ids = []
            for chunk in _chunks(reqs):
                ids.append(client.messages.batches.create(requests=chunk).id)
                print(f"round {rnd}: submitted batch {ids[-1]} with {len(chunk)} requests", flush=True)
            r = {"batch_ids": ids, "requests": len(reqs), "collected": False}
            state["rounds"].append(r)
            _save(spath, state)
        if r["collected"]:
            continue
        _wait(client, r["batch_ids"], poll)
        failed = 0
        for b in r["batch_ids"]:
            for res in client.messages.batches.results(b):
                i = res.custom_id.split("-")[1][1:]
                if res.result.type == "succeeded":
                    replies.setdefault(i, []).append(backend.record(res.result.message))
                else:                                   # errored or expired: no reply, asked again next round
                    replies.setdefault(i, []).append(None)
                    failed += 1
        r["collected"], r["failed"] = True, failed
        state["usage"] = backend.usage
        _save(spath, state)
        print(f"round {rnd}: collected {r['requests']} replies ({failed} errored or expired)", flush=True)

    written, missing = 0, []
    name = f"{backend.name}/{prompt}"
    with open(out_path, "a", encoding="utf-8") as f:
        for i, (sid, st, _) in enumerate(items):
            if sid in done:
                continue
            got = replies.get(str(i), [])
            ratings = [x for x in map(lambda t: prompts.parse_rating(t or ""), got) if x is not None][:n_samples]
            if i < 3:
                print(f"[{name}] sample reply: {next((t for t in got if t), None)!r} -> ratings {ratings}", flush=True)
            if not ratings:
                missing.append(sid)
                continue
            f.write(json.dumps({"id": sid, "system": name, "score": sum(ratings) / len(ratings),
                                "ratings": ratings, "prompt": prompt, "batch": True}) + "\n")
            written += 1
    if missing:
        raise RuntimeError(f"{len(missing)} statements got no usable rating in {1 + MAX_EXTRA_TRIES} rounds, "
                           f"e.g. {missing[:3]}; rerun with --resume (without --batch) to score them directly")
    return written
