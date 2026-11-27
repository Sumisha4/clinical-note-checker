"""The trained checker as a scorer for ``notecheck.baselines.run`` (``--system checker --adapter DIR``).

Score = P(No), the probability the statement is not supported, from one forward pass.
"""
from __future__ import annotations

import json
from pathlib import Path

from .model import load_base, p_unsupported


class CheckerScorer:
    def __init__(self, adapter: str | Path, batch: int = 4, load_in_4bit: bool = True):
        from peft import PeftModel

        adapter = Path(adapter)
        cfg_path = adapter.parent / "checker_config.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        tok, base = load_base(cfg.get("base_model", "Qwen/Qwen3-8B"), load_in_4bit=load_in_4bit)
        self.model = PeftModel.from_pretrained(base, adapter).eval()
        self.tok, self.batch = tok, batch
        self.name = f"checker/{adapter.parent.name}"

    def score(self, statements: list[str], transcript: str) -> list[dict]:
        return [{"score": p} for p in p_unsupported(self.model, self.tok, transcript, statements, self.batch)]
