"""Model plumbing shared by training and scoring: loading, tokenising, reading the score.

The answer is a single token ("Yes" or "No") right after the chat template's assistant
header. Training puts the loss on that token only; scoring reads the logits at that same
position and returns P(No) = softmax over the two answer tokens, so the two always agree.
"""
from __future__ import annotations

from .data import SUPPORTED, UNSUPPORTED, messages

BASE_MODEL = "Qwen/Qwen3-8B"
MAX_LEN = 4096          # longest training prompt is about 3.5k tokens


def prompt_text(tok, transcript: str, statement: str) -> str:
    return tok.apply_chat_template(messages(transcript, statement), add_generation_prompt=True,
                                   enable_thinking=False, tokenize=False)


def answer_ids(tok) -> tuple[int, int]:
    """Token ids of "Yes" and "No"; each must be a single token."""
    ids = []
    for word in (SUPPORTED, UNSUPPORTED):
        t = tok(word, add_special_tokens=False)["input_ids"]
        if len(t) != 1:
            raise ValueError(f"answer {word!r} is {len(t)} tokens for this tokenizer; expected 1")
        ids.append(t[0])
    return ids[0], ids[1]


def encode(tok, example: dict, max_len: int = MAX_LEN) -> dict | None:
    """input_ids and labels for one example; None if the prompt is longer than max_len."""
    yes, no = answer_ids(tok)
    prompt = tok(prompt_text(tok, example["transcript"], example["statement"]),
                 add_special_tokens=False)["input_ids"]
    if len(prompt) + 1 > max_len:
        return None
    target = no if example["answer"] == UNSUPPORTED else yes
    return {"input_ids": prompt + [target], "labels": [-100] * len(prompt) + [target]}


def compute_dtype():
    import torch
    if not torch.cuda.is_available():
        return torch.float32                     # CPU smoke tests only
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def load_base(model_name: str = BASE_MODEL, load_in_4bit: bool = True):
    """Tokenizer and base model, 4-bit NF4 by default (QLoRA)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = compute_dtype()
    kw = {}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", dtype=dtype, **kw)
    model.config.use_cache = False
    if torch.cuda.is_available():
        print(f"loaded {model_name} on {torch.cuda.get_device_name(0)}, compute dtype {dtype}", flush=True)
    return tok, model


def p_unsupported(model, tok, transcript: str, statements: list[str], batch: int = 4) -> list[float]:
    """P(No) for each statement against one transcript. Left padding, so the answer position is last."""
    import torch

    yes, no = answer_ids(tok)
    texts = [prompt_text(tok, transcript, s) for s in statements]
    side, tok.padding_side = tok.padding_side, "left"
    out: list[float] = []
    try:
        i = 0
        while i < len(texts):
            chunk = texts[i:i + batch]
            enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            try:
                with torch.no_grad():
                    logits = model(**enc).logits[:, -1, :]
            except torch.OutOfMemoryError:
                if batch == 1:
                    raise
                torch.cuda.empty_cache()
                batch = max(1, batch // 2)
                continue
            two = torch.stack([logits[:, yes], logits[:, no]], dim=-1).float()
            out += torch.softmax(two, dim=-1)[:, 1].tolist()
            i += len(chunk)
    finally:
        tok.padding_side = side
    return out
