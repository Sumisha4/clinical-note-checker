"""Existing fact-checkers used as baselines. Both return P(supported); the score is 1 - P."""
from __future__ import annotations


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
