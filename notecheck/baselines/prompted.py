"""Prompted baselines: the score is the mean of five sampled 0-100 ratings (plan section 2)."""
from __future__ import annotations

from typing import Protocol

from . import prompts

N_SAMPLES = 5
MAX_EXTRA_TRIES = 2     # per sample, when a reply has no usable rating


class Backend(Protocol):
    name: str

    def sample(self, transcript: str, statement: str, prompt: str) -> str | None:
        """One sampled reply (None if the model declined)."""


class PromptedScorer:
    def __init__(self, backend: Backend, prompt: str = "v1", n_samples: int = N_SAMPLES):
        self.backend, self.prompt, self.n_samples = backend, prompt, n_samples
        self.name = f"{backend.name}/{prompt}"
        self._shown = 0

    def score(self, statements: list[str], transcript: str) -> list[dict]:
        workers = getattr(self.backend, "parallel", 1)
        if workers <= 1 or len(statements) < 2:
            return [self._one(st, transcript) for st in statements]
        # API backends: the first statement goes alone so the transcript is cached before the rest
        # are sent side by side; results keep the order of the statements
        from concurrent.futures import ThreadPoolExecutor

        first = self._one(statements[0], transcript)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rest = list(pool.map(lambda st: self._one(st, transcript), statements[1:]))
        return [first] + rest

    def _one(self, st: str, transcript: str) -> dict:
        ratings: list[int] = []
        seen: list[str | None] = []                  # raw replies, shown if none can be used
        if hasattr(self.backend, "sample_many"):     # local models: all samples in one generate call
            replies = self.backend.sample_many(transcript, st, self.prompt, self.n_samples)
            seen += replies
            ratings = [r for r in map(prompts.parse_rating, replies) if r is not None]
        for _ in range(self.n_samples - len(ratings)):
            for _try in range(1 + MAX_EXTRA_TRIES):
                reply = self.backend.sample(transcript, st, self.prompt)
                seen.append(reply)
                r = prompts.parse_rating(reply or "")
                if r is not None:
                    ratings.append(r)
                    break
        if self._shown < 3:                          # first replies of a run, for the log
            self._shown += 1
            print(f"[{self.name}] sample reply: {seen[0]!r} -> ratings {ratings}", flush=True)
        if not ratings:
            raise RuntimeError(f"{self.name}: no usable rating for statement {st!r}; "
                               f"replies were: {[x for x in seen[:4]]!r}")
        return {"score": sum(ratings) / len(ratings), "ratings": ratings, "prompt": self.prompt}


class ClaudeBackend:
    """Claude Sonnet 5.5, the frontier reference.

    Sampling parameters are fixed by the API on this model, so the five ratings come
    from five separate requests. The transcript is a cached prefix; the statement
    follows it. Fallback to another model is deliberately not enabled: a reply from a
    different model would no longer be this baseline. A declined request counts as a
    reply with no rating.
    """

    def __init__(self, model: str = "claude-sonnet-5-5", effort: str = "high", max_tokens: int = 16000,
                 parallel: int = 1):
        import threading

        import anthropic

        self.parallel, self._lock = parallel, threading.Lock()

        self.client = anthropic.Anthropic(max_retries=5)
        self.model, self.effort, self.max_tokens = model, effort, max_tokens
        self.name = f"{model}@{effort}"
        self.usage = {"requests": 0, "input": 0, "cache_write": 0, "cache_read": 0, "output": 0}

    def params(self, transcript: str, statement: str, prompt: str) -> dict:
        """The request body; the same for a direct request and for one in a message batch."""
        return dict(
            model=self.model,
            max_tokens=self.max_tokens,
            output_config={"effort": self.effort},
            system=prompts.SYSTEM,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": prompts.transcript_block(transcript),
                 "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": prompts.statement_block(statement, prompt)},
            ]}],
        )

    def record(self, resp) -> str | None:
        """Add a reply's billed tokens to the run's usage; its text, or None if declined."""
        u = resp.usage
        with self._lock:
            self.usage["requests"] += 1
            self.usage["input"] += u.input_tokens
            self.usage["cache_write"] += u.cache_creation_input_tokens or 0
            self.usage["cache_read"] += u.cache_read_input_tokens or 0
            self.usage["output"] += u.output_tokens
        if resp.stop_reason == "refusal":
            return None
        return "".join(b.text for b in resp.content if b.type == "text")

    def sample(self, transcript: str, statement: str, prompt: str) -> str | None:
        return self.record(self.client.messages.create(**self.params(transcript, statement, prompt)))


class HFChatBackend:
    """A local chat model through transformers (Qwen3-8B, prompted, before any training)."""

    def __init__(self, model: str = "Qwen/Qwen3-8B", temperature: float = 0.7, max_new_tokens: int = 96,
                 load_in_4bit: bool = True, device_map="auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model)
        kw = {}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        # half precision for everything that is not 4-bit: in full precision the embeddings and the
        # attention cache alone filled a 15 GB T4 (out of memory on the first statement, 18 Nov)
        self.model = AutoModelForCausalLM.from_pretrained(model, device_map=device_map, torch_dtype=torch.float16, **kw)
        self.temperature, self.max_new_tokens = temperature, max_new_tokens
        self.name = f"{model.split('/')[-1]}-prompted"

    def sample_many(self, transcript: str, statement: str, prompt: str, n: int) -> list[str]:
        import torch

        messages = [
            {"role": "system", "content": prompts.SYSTEM},
            {"role": "user", "content": prompts.transcript_block(transcript) + "\n\n"
                                        + prompts.statement_block(statement, prompt)},
        ]
        text = self.tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False,
                                            tokenize=False)
        enc = self.tok(text, return_tensors="pt").to(self.model.device)
        width = enc["input_ids"].shape[1]

        def draw(k: int) -> list[str]:
            with torch.no_grad():
                gen = self.model.generate(**enc, do_sample=True, temperature=self.temperature,
                                          max_new_tokens=self.max_new_tokens, num_return_sequences=k,
                                          pad_token_id=self.tok.eos_token_id)
            return [self.tok.decode(g[width:], skip_special_tokens=True) for g in gen]

        try:
            return draw(n)
        except torch.OutOfMemoryError:           # long transcript on a small GPU: one sample at a time
            torch.cuda.empty_cache()
            return [draw(1)[0] for _ in range(n)]

    def sample(self, transcript: str, statement: str, prompt: str) -> str | None:
        return self.sample_many(transcript, statement, prompt, 1)[0]
