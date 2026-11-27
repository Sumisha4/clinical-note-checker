"""QLoRA fine-tuning of Qwen3-8B as a note checker (plan section 3).

    python -m notecheck.checker.train --statements data/train/pilot_statements.jsonl \
        --transcripts data/train/pilot_transcripts.jsonl --out runs/checker/pilot

Writes the LoRA adapter, the tokenizer and ``checker_config.json`` to ``--out``. Ten percent
of the training-pool visits are held out (whole visits) to report validation loss and
detection; the development set is never read here, so it stays free for tuning decisions.

Quick debug run (a few steps, to check the pipeline end to end on a small GPU):

    python -m notecheck.checker.train ... --out runs/checker/debug --max-steps 20 --limit 64
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from . import data
from .model import BASE_MODEL, MAX_LEN, encode, load_base, p_unsupported

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=data.ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:                      # a copy without .git (cluster upload) carries a GIT_COMMIT file
        f = data.ROOT / "GIT_COMMIT"
        return f.read_text().strip() if f.exists() else None


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, rows: list[dict]) -> dict:
        import torch

        width = max(len(r["input_ids"]) for r in rows)
        ids, labels, mask = [], [], []
        for r in rows:
            pad = width - len(r["input_ids"])
            ids.append(r["input_ids"] + [self.pad_id] * pad)
            labels.append(r["labels"] + [-100] * pad)
            mask.append([1] * len(r["input_ids"]) + [0] * pad)
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(mask)}


def evaluate_held_out(model, tok, examples: list[dict], batch: int) -> dict:
    """Detection on held-out training-pool visits, scored like the development set."""
    from ..dev_eval import report

    model.eval()
    by_visit: dict[str, list[dict]] = {}
    for e in examples:
        by_visit.setdefault(e["transcript"], []).append(e)
    scores = {}
    for transcript, items in by_visit.items():
        for e, p in zip(items, p_unsupported(model, tok, transcript, [x["statement"] for x in items], batch)):
            scores[e["id"]] = p
    rows = [{"id": e["id"], "is_error": e["answer"] == data.UNSUPPORTED, "error_type": e["error_type"]}
            for e in examples]
    return report(rows, scores)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--statements", required=True)
    ap.add_argument("--transcripts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-model", default=BASE_MODEL)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=1, help="per-device batch size")
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=-1, help="debug: stop after this many optimizer steps")
    ap.add_argument("--limit", type=int, help="debug: use only the first N training examples")
    ap.add_argument("--score-batch", type=int, default=4)
    ap.add_argument("--eval-steps", type=int, default=50, help="validation loss and checkpoint every N optimizer steps")
    ap.add_argument("--max-eval", type=int, help="cap the held-out examples used for the in-training validation loss")
    ap.add_argument("--no-4bit", action="store_true", help="load the base model unquantised (CPU smoke tests)")
    a = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainingArguments, set_seed

    set_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    examples = data.load(a.statements, a.transcripts)
    train_ex, val_ex = data.split_by_visit(examples, a.val_fraction, a.seed)
    if a.limit:
        train_ex, val_ex = train_ex[:a.limit], val_ex[:max(8, a.limit // 4)]
    print(f"{len(train_ex)} training and {len(val_ex)} held-out examples "
          f"from {len({e['base_visit'] for e in examples})} visits", flush=True)

    tok, model = load_base(a.base_model, load_in_4bit=not a.no_4bit)
    enc_train = [x for x in (encode(tok, e, a.max_len) for e in train_ex) if x]
    enc_val = [x for x in (encode(tok, e, a.max_len) for e in val_ex) if x]
    if a.max_eval:
        enc_val = enc_val[:a.max_eval]
    dropped = len(train_ex) - len(enc_train)
    if dropped:
        print(f"dropped {dropped} training examples longer than {a.max_len} tokens", flush=True)

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
                                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    args = TrainingArguments(
        output_dir=str(out / "trainer"), num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr, lr_scheduler_type="cosine",
        warmup_steps=0.05, weight_decay=0.0, bf16=bf16, fp16=cuda and not bf16,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit" if cuda else "adamw_torch", logging_steps=5, eval_strategy="steps" if enc_val else "no",
        eval_steps=a.eval_steps, save_strategy="steps", save_steps=a.eval_steps, save_total_limit=2,
        report_to="none", seed=a.seed, remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=enc_train, eval_dataset=enc_val or None,
                      data_collator=Collator(tok.pad_token_id))
    t0 = time.time()
    resume = any((out / "trainer").glob("checkpoint-*"))      # a requeued job continues where it stopped
    if resume:
        print("resuming from the last checkpoint in", out / "trainer", flush=True)
    trainer.train(resume_from_checkpoint=resume or None)
    minutes = (time.time() - t0) / 60

    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    held_out = evaluate_held_out(model, tok, val_ex, a.score_batch) if val_ex else None
    config = {
        "base_model": a.base_model, "question": data.QUESTION, "answers": [data.SUPPORTED, data.UNSUPPORTED],
        "score": "P(No) over the two answer tokens", "max_len": a.max_len,
        "train_statements": {"path": a.statements, "sha256": sha256(a.statements)},
        "train_transcripts": {"path": a.transcripts, "sha256": sha256(a.transcripts)},
        "n_train": len(enc_train), "n_held_out": len(val_ex), "dropped_too_long": dropped,
        "hyperparameters": {k: getattr(a, k) for k in ("epochs", "lr", "batch", "grad_accum", "lora_r",
                                                       "lora_alpha", "lora_dropout", "val_fraction", "seed",
                                                       "max_steps", "limit", "no_4bit", "eval_steps", "max_eval")},
        "git_commit": git_commit(), "train_minutes": round(minutes, 1),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "log_history": trainer.state.log_history, "held_out": held_out,
    }
    (out / "checker_config.json").write_text(json.dumps(config, indent=1) + "\n")
    if held_out:
        print("held-out detection at <=5% false flags:",
              {str(k): f"{v['detected']}/{v['n']}" for k, v in held_out["by_type"].items()},
              f"PR area {held_out['pr_area']:.3f}", flush=True)
    print(f"saved adapter to {out / 'adapter'} ({minutes:.1f} min)")


if __name__ == "__main__":
    main()
