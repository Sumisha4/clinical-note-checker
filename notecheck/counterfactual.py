"""Counterfactual training data with neutral edits (plan section 3).

For a statement of a training visit's reference note, a language model rewrites the one
transcript turn that supports it, so that the statement becomes negated, attributed to another
person, changed in value, or unmentioned. The note keeps its wording and the label is exact. An
equal number of neutral edits paraphrase a supporting turn without changing its facts, so that
an edited turn is not by itself a sign of an error.

Sources (notecheck/train_sources.py): the 133 ACI-Bench training-pool visits (CLAUDE.md rule 6),
MTS-Dialog and MedSynth, with near-duplicates of E1, E2 and development transcripts removed. Every
row carries its "source". The rewriting model is Llama-3.3-70B, used for nothing else, so no
compared system shapes the training data.

A statement is used only if at least two of its content words occur in exactly one turn: that
turn carries the fact, so editing it changes what the transcript supports (the strict check of
build_e3; the development set's attribution template lacked it). Every rewrite is checked by
fixed rules before it is kept, and retried with sampling when it fails:

    wrong_value    a number of the statement no longer occurs in the turn, and the turn has a new one
    negation       the turn's negation words changed, most of the fact's words are still there
    attribution    a new person (mother, husband, ...) appears, most of the fact's words are still there
    not_mentioned  none of the fact's words that occur only in this turn are left
    neutral        same numbers, same negation words, same people, most of the fact's words kept

Each edit gives one transcript, its target statement and up to two controls: sentences of the same
note that share no content word with the edited turn. Output, in the format of data/train/pilot_*:

    data/train/cf_statements.jsonl   error_type: one of the four errors, "neutral" or "control"
    data/train/cf_transcripts.jsonl
    data/train/cf_counts.json

Training without neutral edits (experiment 2) drops the rows with error_type "neutral"; their
transcripts are then unused. Model replies are cached in --cache, so an interrupted run resumes.

    python -m notecheck.counterfactual --model meta-llama/Llama-3.3-70B-Instruct --cache runs/cf/cache.jsonl
    python -m notecheck.counterfactual --dry-run --limit-visits 2      # print prompts, call no model
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from .devset import ROOT, SEED, _turns_with, content_words, note_sentences, number_word, words
from . import train_sources

OUT_DIR = ROOT / "data/train"
ERROR_TYPES = ("wrong_value", "negation", "attribution", "not_mentioned")
PER_VISIT_PER_TYPE = 4          # as the pilot data
# MedSynth notes are long (about 30 edits a visit at 4 per type), so 1 per type keeps the total near the
# plan's estimate of 30,000 to 40,000 labelled pairs and the GPU job to about a day
PER_TYPE_BY_SOURCE = {"aci": 4, "mts": 4, "medsynth": 1}
CONTROLS_PER_EDIT = 2
ATTEMPTS = 3                    # first greedy, then sampled
CACHE_CHUNK = 64                # rewrites per cache flush (a requeued job loses at most one chunk)

NEGATION = {"no", "not", "never", "none", "nothing", "without", "denies", "denied", "deny", "negative",
            "n't", "nt", "dont", "doesnt", "didnt", "isnt", "wasnt", "havent", "hasnt", "cannot", "cant",
            "nope", "neither", "nor", "yes", "yeah", "yep"}
PEOPLE = {"mother", "mom", "mum", "father", "dad", "wife", "husband", "son", "daughter", "sister", "brother",
          "grandmother", "grandfather", "grandma", "grandpa", "aunt", "uncle", "cousin", "friend", "friends",
          "coworker", "neighbor", "neighbour", "partner", "boyfriend", "girlfriend", "roommate", "niece",
          "nephew", "parents", "kids", "child", "children", "baby", "boss", "colleague"}

SYSTEM = ("You edit one turn of a doctor-patient conversation. Reply with the edited turn only: no "
          "speaker label, no quotation marks, no explanation. Keep the speaker's spoken style, casing "
          "and punctuation, and about the same length. Change nothing beyond what is asked.")

INSTRUCTION = {
    "negation": ("Rewrite the TARGET turn so that it states the opposite of the statement: what is present "
                 "becomes absent, a yes becomes a no, or the reverse. Keep the same topic and as many of "
                 "the same words as possible."),
    "attribution": ("Rewrite the TARGET turn so that the fact in the statement is about another person, for "
                    "example the patient's mother, husband or friend, and no longer about the patient. Keep "
                    "the rest of the turn."),
    "wrong_value": ("Rewrite the TARGET turn so that the number the statement relies on (a dose, count, "
                    "frequency, duration, age or measurement) is a different, plausible value. Change only "
                    "that value."),
    "not_mentioned": ("Rewrite the TARGET turn so that it no longer mentions the fact in the statement at "
                      "all, while remaining a natural turn of the conversation. Do not state the opposite "
                      "and do not add a new medical fact."),
    "neutral": ("Paraphrase the TARGET turn: say the same things in different words. Keep every number, "
                "every yes or no, every negation, and who each fact is about. The statement must remain "
                "fully supported by the turn."),
}

USER = ("Conversation excerpt:\n{context}\n\nStatement from the clinical note:\n{statement}\n\n"
        "{instruction}\n\nTARGET turn ({speaker}):\n{target}")


# ---- choosing statements ----

def evidence_turn(sentence: str, turns: list[dict]) -> tuple[int, list[str]] | None:
    """The turn that alone carries the sentence: the most of its content words that occur in
    exactly one turn, at least two of them. Returns (turn index, those words)."""
    by_turn: dict[int, list[str]] = {}
    for k in sorted(content_words(sentence)):
        hits = _turns_with(turns, {k})
        if len(hits) == 1:
            by_turn.setdefault(hits[0], []).append(k)
    if not by_turn:
        return None
    i, ks = min(by_turn.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    return (i, ks) if len(ks) >= 2 else None


def numbers(text: str) -> list[str]:
    """Numbers as digits, with number words converted (twenty-five -> 25)."""
    word_to_n = {number_word(n): str(n) for n in range(100) if number_word(n)}
    out = []
    for w in words(text):
        if re.fullmatch(r"\d+(?:\.\d+)?", w):
            out.append(w)
        elif w in word_to_n:
            out.append(word_to_n[w])
    return out + re.findall(r"\d+\.\d+", text)


def eligible(error_type: str, sentence: str, turn: dict) -> bool:
    if error_type == "wrong_value":
        return bool(set(numbers(sentence)) & set(numbers(turn["text"])))
    if error_type == "attribution":
        return not re.match(r"\s*(I|We)\b", sentence)       # the doctor's own plan, not a patient fact
    return True


def tasks_for_visit(vid: str, note: str, turns: list[dict], rng: random.Random, per_type: int) -> list[dict]:
    """Up to per_type statements for each error type, and as many neutral edits, all distinct."""
    cands = []
    for s in note_sentences(note):
        ev = evidence_turn(s, turns)
        if ev:
            cands.append((s, ev[0], ev[1]))
    rng.shuffle(cands)
    used, tasks = set(), []
    for et in ERROR_TYPES:
        picked = [c for c in cands if c[0] not in used and eligible(et, c[0], turns[c[1]])][:per_type]
        for j, (s, i, ks) in enumerate(picked, 1):
            used.add(s)
            tasks.append({"visit": vid, "type": et, "j": j, "statement": s, "turn": i, "unique": ks})
    # as many neutral edits as error edits: unused statements first, then statements that also have
    # an error edit, so the same sentence is seen once supported and once not
    n_neutral = len(tasks)
    order = [c for c in cands if c[0] not in used] + [c for c in cands if c[0] in used]
    for j, (s, i, ks) in enumerate(order[:n_neutral], 1):
        tasks.append({"visit": vid, "type": "neutral", "j": j, "statement": s, "turn": i, "unique": ks})
    return tasks


def prompt(task: dict, turns: list[dict]) -> list[dict]:
    i = task["turn"]
    ctx = "\n".join(f"[{t['n']}] {t['speaker']}: {t['text']}" for t in turns[max(0, i - 2): i + 3])
    user = USER.format(context=ctx, statement=task["statement"], instruction=INSTRUCTION[task["type"]],
                       speaker=turns[i]["speaker"], target=turns[i]["text"])
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


# ---- checking a rewrite ----

def clean(reply: str, speaker: str) -> str:
    text = (reply or "").strip().split("\n\n")[0].strip()
    text = re.sub(rf"^\s*(\[\d+\]\s*)?({re.escape(speaker)}|target(?: turn)?)\s*:\s*", "", text, flags=re.I)
    return text.strip().strip('"').strip()


def _neg(text: str) -> Counter:
    # apostrophes dropped first: "don't" -> "dont", ACI's "do n't" -> "nt"
    return Counter(w for w in re.findall(r"[a-z]+", text.lower().replace("'", "")) if w in NEGATION)


def _people(text: str) -> set[str]:
    return {w for w in words(text) if w in PEOPLE}


def check(task: dict, old: str, new: str) -> str | None:
    """None if the rewrite does what its type asks; otherwise the reason it is rejected."""
    if CUT_OFF.strip() in new:
        return "cut off at the token cap"
    if not new or new.lower() == old.lower():
        return "unchanged or empty"
    low = 0.1 if task["type"] == "not_mentioned" else 0.4      # removing a fact may leave little
    if not low <= len(new) / max(1, len(old)) <= 2.5:
        return "length"
    kept = [k for k in task["unique"] if k in set(words(new))]
    most = len(kept) * 2 >= len(task["unique"])
    t = task["type"]
    if t == "wrong_value":
        gone = set(numbers(task["statement"])) & set(numbers(old)) - set(numbers(new))
        return None if gone and set(numbers(new)) - set(numbers(old)) else "value not changed"
    if t == "negation":
        return None if _neg(old) != _neg(new) and most else "negation not changed or fact lost"
    if t == "attribution":
        return None if _people(new) - _people(old) and most else "no new person or fact lost"
    if t == "not_mentioned":
        return None if not kept else "fact still mentioned"
    if t == "neutral":
        if sorted(numbers(old)) != sorted(numbers(new)):
            return "numbers changed"
        if _neg(old) != _neg(new):
            return "negation changed"
        if _people(old) != _people(new):
            return "people changed"
        return None if len(kept) * 3 >= 2 * len(task["unique"]) else "fact words lost"
    raise ValueError(t)


# ---- rewriting backends ----

CUT_OFF = "[cut off at the token cap] "


class HFRewriter:
    """A local chat model through transformers, batched; greedy on the first attempt.

    ``max_new_tokens`` is a ceiling, not a target: generation stops at the end-of-turn token, and
    prompts are batched by length so a batch does not wait on one long turn. The longest ACI target
    turn is 672 words (about 900 tokens), so 2,048 leaves room for a rewrite of up to twice that.
    A reply that reaches the ceiling without ending is returned with the CUT_OFF prefix, and
    ``check`` rejects it: a turn that stops halfway is a surface cue, not an edit (Bram, PR #3).
    """

    def __init__(self, model: str, load_in_4bit: bool = True, batch_size: int = 16, max_new_tokens: int = 2048):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                                                           bnb_4bit_quant_type="nf4")
        self.model = AutoModelForCausalLM.from_pretrained(model, device_map="auto", torch_dtype=torch.bfloat16, **kw)
        self.name, self.batch_size, self.max_new_tokens = model, batch_size, max_new_tokens

    def rewrite(self, prompts: list[list[dict]], attempt: int) -> list[str]:
        import torch

        texts = [self.tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in prompts]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))      # similar lengths share a batch
        stops = self.model.generation_config.eos_token_id
        stops = set(stops if isinstance(stops, list) else [stops]) | {self.tok.pad_token_id, self.tok.eos_token_id}
        out: list[str | None] = [None] * len(texts)
        for b in range(0, len(order), self.batch_size):
            idx = order[b: b + self.batch_size]
            enc = self.tok([texts[i] for i in idx], return_tensors="pt", padding=True).to(self.model.device)
            sample = {"do_sample": True, "temperature": 0.7, "top_p": 0.95} if attempt else {"do_sample": False}
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=self.max_new_tokens,
                                          pad_token_id=self.tok.pad_token_id, **sample)
            new = gen[:, enc["input_ids"].shape[1]:]
            for i, row in zip(idx, new):
                text = self.tok.decode(row, skip_special_tokens=True)
                cut = len(row) >= self.max_new_tokens and not (set(row.tolist()) & stops)
                out[i] = CUT_OFF + text if cut else text
        return out


# ---- the run ----

def _key(task: dict, attempt: int) -> str:
    raw = f"{task['visit']}|{task['type']}|{task['statement']}|{task['turn']}|{attempt}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def _read_cache(path: Path | None) -> dict:
    if not path or not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["key"]: r["reply"] for r in map(json.loads, filter(str.strip, f))}


def in_shard(task: dict, shard: tuple[int, int] | None) -> bool:
    """Whether this job rewrites the task. Tasks split by their key, so every shard sees the same task list."""
    return shard is None or int(_key(task, 0), 16) % shard[1] == shard[0]


def generate(visits: list[dict], rewriter, cache_path: Path | None, per_type: int | None = None,
             seed: int = SEED + 2, attempts: int = ATTEMPTS,
             shard: tuple[int, int] | None = None) -> tuple[list[dict], Counter, dict]:
    """Rewrite each task's turn until a rewrite passes its check. Returns accepted edits and counts.

    With ``shard=(i, n)`` only the tasks of shard i of n are sent to the model; run n such jobs at once
    (each with its own cache file), then assemble from the joined caches with no model."""
    rng = random.Random(seed)
    cache = _read_cache(cache_path)
    stats: Counter = Counter(visits=len(visits))
    turns_of, pending = {}, []
    for v in sorted(visits, key=lambda r: r["id"]):
        turns = v["turns"]
        turns_of[v["id"]] = turns
        k = per_type or PER_TYPE_BY_SOURCE.get(v["source"], PER_VISIT_PER_TYPE)
        for t in tasks_for_visit(v["id"], v["note"], turns, rng, k):
            stats[f"tried_{t['type']}"] += 1
            stats[f"tried_source_{v['source']}"] += 1
            pending.append(t)
    accepted = []
    out = open(cache_path, "a", encoding="utf-8") if cache_path else None
    try:
        for attempt in range(attempts):
            need = [t for t in pending if _key(t, attempt) not in cache and in_shard(t, shard)]
            # rewrite in chunks and flush each one, so a job killed mid-attempt resumes from the cache
            for c in range(0, len(need) if rewriter is not None else 0, CACHE_CHUNK):
                chunk = need[c:c + CACHE_CHUNK]
                replies = rewriter.rewrite([prompt(t, turns_of[t["visit"]]) for t in chunk], attempt)
                for t, r in zip(chunk, replies):
                    cache[_key(t, attempt)] = r
                    if out:
                        out.write(json.dumps({"key": _key(t, attempt), "visit": t["visit"], "type": t["type"],
                                              "attempt": attempt, "reply": r}, ensure_ascii=False) + "\n")
                if out:
                    out.flush()
            still = []
            for t in pending:
                reply = cache.get(_key(t, attempt))
                if reply is None:
                    still.append(t)
                    continue
                old = turns_of[t["visit"]][t["turn"]]
                new = clean(reply, old["speaker"])
                why = check(t, old["text"], new)
                if why is None:
                    accepted.append({**t, "new_text": new, "attempt": attempt})
                else:
                    stats[f"rejected_{t['type']}:{why}"] += 1
                    still.append(t)
            pending = still
    finally:
        if out:
            out.close()
    for t in pending:
        stats[f"dropped_{t['type']}"] += 1
    return accepted, stats, turns_of


def assemble(accepted: list[dict], turns_of: dict, notes: dict, stats: Counter, seed: int = SEED + 2,
             tag: str = "cf", source_of: dict | None = None) -> tuple[list[dict], list[dict], dict]:
    source_of = source_of or {}
    rng = random.Random(seed + 1)
    statements, transcripts = [], []
    for a in sorted(accepted, key=lambda a: (a["visit"], a["type"], a["j"])):
        vid, i = a["visit"], a["turn"]
        tid = f"{vid}~cf_{a['type']}{a['j']}"
        edited = [dict(t) for t in turns_of[vid]]
        old_text = edited[i]["text"]
        edited[i]["text"] = a["new_text"]
        is_error = a["type"] != "neutral"
        desc = f"turn {i + 1} rewritten ({a['type']})"
        src = source_of.get(vid, "aci")
        stats[f"edited_source_{src}"] += 1
        transcripts.append({"visit_id": tid, "set": tag.upper(), "base_visit": vid, "source": src, "template": a["type"],
                            "edit": desc, "original_turn": old_text, "turns": edited})
        statements.append({"id": f"{tag.upper()}-{tid}-t", "set": tag.upper(), "visit_id": tid, "base_visit": vid, "source": src,
                           "statement": a["statement"], "is_error": is_error, "error_type": a["type"],
                           "edit": desc, "evidence_turns": [] if a["type"] == "not_mentioned" else [i + 1]})
        stats[f"edited_{a['type']}"] += 1
        touched = content_words(old_text) | content_words(a["new_text"])
        pool = [c for c in note_sentences(notes[vid]) if c != a["statement"] and not (content_words(c) & touched)]
        rng.shuffle(pool)
        for c_i, c in enumerate(pool[:CONTROLS_PER_EDIT], 1):
            statements.append({"id": f"{tag.upper()}-{tid}-c{c_i}", "set": tag.upper(), "visit_id": tid,
                               "base_visit": vid, "source": src, "statement": c, "is_error": False, "error_type": "control",
                               "edit": "", "evidence_turns": []})
            stats["controls"] += 1
    stats["statements"] = len(statements)
    stats["errors"] = sum(s["is_error"] for s in statements)
    return statements, transcripts, dict(sorted(stats.items()))


def write(statements: list[dict], transcripts: list[dict], counts: dict, out_dir: Path, tag: str = "cf") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, items in ((f"{tag}_statements.jsonl", statements), (f"{tag}_transcripts.jsonl", transcripts)):
        with open(out_dir / name, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")
    (out_dir / f"{tag}_counts.json").write_text(json.dumps(counts, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="meta-llama/Llama-3.3-70B-Instruct")
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=2048, help="ceiling per rewrite; a reply reaching it is rejected")
    ap.add_argument("--cache", default="runs/cf/cache.jsonl", help="model replies; an interrupted run resumes")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--tag", default="cf", help="output file prefix: <tag>_statements.jsonl, ...")
    ap.add_argument("--per-type", type=int, help=f"edits per error type per visit; default {PER_TYPE_BY_SOURCE}")
    ap.add_argument("--sources", default="aci,mts,medsynth", help="comma-separated: aci, mts, medsynth")
    ap.add_argument("--limit-visits", type=int, help="first N visits of each source only (smoke test)")
    ap.add_argument("--medsynth-visits", type=int, default=2000,
                    help="MedSynth visits to use (one per ICD-10 code, in row order); lower it to fit the GPU budget")
    ap.add_argument("--shard", help="I/N: rewrite only shard I of N (0-based); run N jobs, each with its own --cache")
    ap.add_argument("--assemble-only", action="store_true",
                    help="load no model: build the output files from --cache (join the shard caches into it first)")
    ap.add_argument("--dry-run", action="store_true", help="print the first prompts and counts; call no model")
    a = ap.parse_args()
    shard = tuple(int(x) for x in a.shard.split("/")) if a.shard else None

    visits, source_counts = train_sources.load(tuple(a.sources.split(",")), medsynth_visits=a.medsynth_visits)
    if a.limit_visits:
        visits = [v for s in a.sources.split(",") for v in [x for x in visits if x["source"] == s][: a.limit_visits]]
    if a.dry_run:
        rng = random.Random(SEED + 2)
        n = Counter()
        shown = set()
        for v in visits:
            turns = v["turns"]
            ts = tasks_for_visit(v["id"], v["note"], turns, rng,
                                 a.per_type or PER_TYPE_BY_SOURCE.get(v["source"], PER_VISIT_PER_TYPE))
            n.update(t["type"] for t in ts)
            n.update("source_" + v["source"] for t in ts)
            if v["source"] not in shown and ts:
                shown.add(v["source"])
                for t in ts[:: max(1, len(ts) // 3)][:3]:
                    print("=" * 80, t["type"], "| turn", t["turn"] + 1, "| unique:", t["unique"])
                    print(prompt(t, turns)[1]["content"])
        total = sum(v for k, v in n.items() if not k.startswith("source_"))
        print(json.dumps({**source_counts, "tasks": dict(n), "total": total}, indent=1))
        return
    rewriter = None if a.assemble_only else HFRewriter(a.model, load_in_4bit=not a.no_4bit, batch_size=a.batch_size,
                                                       max_new_tokens=a.max_new_tokens)
    cache = Path(a.cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    accepted, stats, turns_of = generate(visits, rewriter, cache, per_type=a.per_type, shard=shard)
    stats["model"] = a.model
    stats.update(source_counts)
    notes = {v["id"]: v["note"] for v in visits}
    st, tr, counts = assemble(accepted, turns_of, notes, stats, tag=a.tag, source_of={v["id"]: v["source"] for v in visits})
    write(st, tr, counts, Path(a.out_dir), tag=a.tag)
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
