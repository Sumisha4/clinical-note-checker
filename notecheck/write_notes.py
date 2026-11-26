"""Write the clinical notes that test set E3 is built from (plan section 4).

Three current models each write one note for each of the 111 transcripts of E1 and E2. The
prompt is the same for every model and is fixed here. Output: one JSON line per note,
{"visit_id", "set", "model", "note"}; a rerun skips notes already written.

    python -m notecheck.write_notes --model claude --out data/e3/notes_claude.jsonl
    python -m notecheck.write_notes --model hf --hf-model Qwen/Qwen3-8B --out data/e3/notes_qwen.jsonl
    python -m notecheck.write_notes --model hf --hf-model google/gemma-3-27b-it --dtype bfloat16 \
        --out data/e3/notes_gemma.jsonl

Both open models run in 4-bit. Qwen3-8B used float16 on a Kaggle T4 (no bfloat16 there); Gemma 3
needs bfloat16, because its activations overflow in float16 (Colab L4). Run instructions are in
cluster/kaggle/ and cluster/colab/. Generation stops at --max-new-tokens; a note that reaches it
is reported as cut short.

Writing a note is not a test run: no checker sees E1 or E2 labels here, only the transcripts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .transcripts import render

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "data/eval"

SYSTEM = "You are a clinician writing the note for a visit you have just finished."
PROMPT = (
    "Transcript of the visit:\n{transcript}\n\n"
    "Write the clinical note for this visit. Use these section headers in capitals, each on its own "
    "line: CHIEF COMPLAINT, HISTORY OF PRESENT ILLNESS, PAST HISTORY, EXAM AND RESULTS, ASSESSMENT AND "
    "PLAN. Under each header write complete sentences, one fact per sentence, and include every drug, "
    "dose, number and duration that was stated. Record only what was said in the visit. Output the "
    "note only."
)


def transcripts() -> list[dict]:
    """The 111 transcripts of E1 and E2, in a fixed order."""
    rows = []
    for name in ("e1", "e2"):
        with open(EVAL / f"{name}_transcripts.jsonl", encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return sorted(rows, key=lambda r: (r["set"], r["visit_id"]))


class ClaudeWriter:
    def __init__(self, model: str = "claude-sonnet-5-5"):
        import anthropic

        self.client = anthropic.Anthropic(max_retries=5)
        self.model = self.name = model

    def write(self, transcript: str) -> str | None:
        resp = self.client.messages.create(
            model=self.model, max_tokens=16000, system=SYSTEM,
            messages=[{"role": "user", "content": PROMPT.format(transcript=transcript)}],
        )
        if resp.stop_reason == "refusal":       # no fallback: the note must come from this model
            return None
        return "".join(b.text for b in resp.content if b.type == "text").strip()


class HFWriter:
    def __init__(self, model: str, load_in_4bit: bool = True, max_new_tokens: int = 2048,
                 dtype: str = "float16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model)
        dtype = getattr(torch, dtype)
        kw = {}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype)
        self.model = AutoModelForCausalLM.from_pretrained(model, device_map="auto", torch_dtype=dtype, **kw)
        self.max_new_tokens, self.name = max_new_tokens, model.split("/")[-1]

    def write(self, transcript: str) -> str | None:
        import torch

        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": PROMPT.format(transcript=transcript)}]
        try:                                     # Qwen3 takes enable_thinking; other templates do not
            text = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                                enable_thinking=False)
        except TypeError:
            text = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        enc = self.tok(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():                    # greedy: one fixed note per model and transcript
            gen = self.model.generate(**enc, do_sample=False, max_new_tokens=self.max_new_tokens,
                                      pad_token_id=self.tok.eos_token_id)
        new = gen[0][enc["input_ids"].shape[1]:]
        if len(new) >= self.max_new_tokens:
            print(f"warning: note cut short at {self.max_new_tokens} new tokens", flush=True)
        return self.tok.decode(new, skip_special_tokens=True).strip()


def run(writer, out_path: str | Path, limit: int | None = None) -> int:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            done = {json.loads(line)["visit_id"] for line in f if line.strip()}
    written = 0
    with open(out_path, "a", encoding="utf-8") as f:
        for t in transcripts()[:limit]:
            if t["visit_id"] in done:
                continue
            print(f"writing {t['visit_id']}", flush=True)
            note = writer.write(render(t["turns"]))
            if not note:
                print(f"no note for {t['visit_id']} ({writer.name} declined or returned nothing)", flush=True)
                continue
            f.write(json.dumps({"visit_id": t["visit_id"], "set": t["set"], "model": writer.name, "note": note},
                               ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            written += 1
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=["claude", "hf"])
    ap.add_argument("--hf-model", default="Qwen/Qwen3-8B")
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, help="write only the first N notes (to check the output)")
    a = ap.parse_args()
    writer = ClaudeWriter() if a.model == "claude" else HFWriter(a.hf_model, load_in_4bit=not a.no_4bit,
                                                                 max_new_tokens=a.max_new_tokens, dtype=a.dtype)
    print(f"wrote {run(writer, a.out, a.limit)} notes to {a.out}")


if __name__ == "__main__":
    main()
