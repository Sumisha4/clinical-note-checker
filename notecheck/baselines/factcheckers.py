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


class AlignScoreScorer:
    """AlignScore, the floor (pip: git+https://github.com/yuh-zha/AlignScore; needs its checkpoint)."""

    def __init__(self, ckpt_path: str, model: str = "roberta-large", device: str = "cuda:0", batch_size: int = 32):
        from alignscore import AlignScore

        self.model = AlignScore(model=model, batch_size=batch_size, device=device, ckpt_path=ckpt_path,
                                evaluation_mode="nli_sp")
        self.name = f"AlignScore-{model}"

    def score(self, statements: list[str], transcript: str) -> list[dict]:
        s = self.model.score(contexts=[transcript] * len(statements), claims=statements)
        return [{"score": 1.0 - float(x)} for x in s]
