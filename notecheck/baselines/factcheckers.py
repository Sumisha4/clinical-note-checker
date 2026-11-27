"""Existing fact-checkers used as baselines. Both return P(supported); the score is 1 - P."""
from __future__ import annotations

import re

_STOP = set("""a an the and or but of to in on at for with by from as is are was were be been being has have had
do does did will would should can could may might this that these those it its he she his her him they their them
i we you your our my me not no patient pt""".split())


class LexicalScorer:
    """Word-overlap floor: the share of a sentence's content words that never occur in the transcript.

    No model and nothing to tune. It shows how far plain word matching gets, which is the
    behaviour the trained fact-checkers must improve on.
    """

    name = "lexical-overlap"

    @staticmethod
    def _words(text: str) -> list[str]:
        return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3 and w not in _STOP]

    def score(self, statements: list[str], transcript: str) -> list[dict]:
        seen = set(self._words(transcript))
        out = []
        for st in statements:
            w = self._words(st)
            out.append({"score": (sum(x not in seen for x in w) / len(w)) if w else 0.0})
        return out


class MiniCheckScorer:
    """Bespoke-MiniCheck-7B, the primary baseline to beat (pip: minicheck[llm])."""

    def __init__(self, model_name: str = "Bespoke-MiniCheck-7B", cache_dir: str = "./ckpts"):
        from minicheck.minicheck import MiniCheck

        self.model = MiniCheck(model_name=model_name, enable_prefix_caching=False, cache_dir=cache_dir)
        self.name = model_name

    def score(self, statements: list[str], transcript: str) -> list[dict]:
        _, prob, _, _ = self.model.score(docs=[transcript] * len(statements), claims=statements)
        return [{"score": 1.0 - float(p)} for p in prob]


def _default_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda:0"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class AlignScoreScorer:
    """AlignScore-large, the floor (pip install --no-deps git+https://github.com/yuh-zha/AlignScore,
    plus pytorch-lightning, scikit-learn, nltk with punkt_tab; checkpoint yzha/AlignScore
    AlignScore-large.ckpt).

    AlignScore pins torch<2, transformers<5 and pytorch-lightning<2. Its scoring code runs unchanged
    on current versions; only its loading does not, so the model is loaded here:
    - ``transformers.AdamW`` (removed in transformers 5) is imported but used only in training;
    - its ``Inferencer`` loads a spaCy model that the nli_sp mode never uses;
    - it calls ``load_from_checkpoint`` on an instance, which Lightning 2 forbids. The Inferencer is
      built without a checkpoint and the checkpoint's weights are loaded after, checking that every
      weight of the model is present (the original used strict=False, which hides a bad load).
    The score is AlignScore's nli_sp: transcript in chunks of about 350 words, the NLI head's
    'aligned' probability for each sentence of the statement, max over chunks, mean over sentences.
    """

    def __init__(self, ckpt_path: str, model: str = "roberta-large", device: str | None = None,
                 batch_size: int = 32):
        import logging
        import sys
        import types

        import torch
        import transformers

        if ckpt_path is None:
            raise ValueError("AlignScore needs --alignscore-ckpt (AlignScore-large.ckpt)")
        if not hasattr(transformers, "AdamW"):
            transformers.AdamW = torch.optim.AdamW            # training only; never called here
        sys.modules.setdefault("spacy", types.SimpleNamespace(load=lambda *a, **k: None))
        import alignscore.inference as inf_mod
        inf_mod.spacy = types.SimpleNamespace(load=lambda *a, **k: None)   # unused by nli_sp

        device = device or _default_device()
        logging.getLogger().disabled = True                   # silence its 'loading UNTRAINED model' warning:
        try:                                                  # the trained weights are loaded just below
            inf = inf_mod.Inferencer(ckpt_path=None, model=model, batch_size=batch_size, device="cpu",
                                     verbose=False)
        finally:
            logging.getLogger().disabled = False
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
        missing, unexpected = inf.model.load_state_dict(state, strict=False)
        unexpected = [k for k in unexpected if not k.endswith("position_ids")]   # a buffer in old checkpoints
        if missing or unexpected:
            raise RuntimeError(f"AlignScore checkpoint does not match: missing {missing[:5]}, "
                               f"unexpected {unexpected[:5]}")
        inf.model.to(device).eval()
        inf.device = device
        inf.nlg_eval_mode = "nli_sp"
        self.model, self.device = inf, device
        self.name = f"AlignScore-{model}"

    def score(self, statements: list[str], transcript: str) -> list[dict]:
        s = self.model.nlg_eval([transcript] * len(statements), statements)[1].tolist()
        return [{"score": 1.0 - float(x)} for x in s]
