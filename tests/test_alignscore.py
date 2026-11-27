import torch

from notecheck.baselines.factcheckers import AlignScoreScorer


class FakeInferencer:
    def nlg_eval(self, contexts, claims):
        assert len(contexts) == len(claims)
        return None, torch.tensor([0.9, 0.25][:len(claims)]), None


def test_score_is_one_minus_alignment():
    s = AlignScoreScorer.__new__(AlignScoreScorer)        # no checkpoint needed
    s.model, s.name = FakeInferencer(), "AlignScore-roberta-large"
    out = s.score(["supported sentence", "unsupported sentence"], "transcript")
    assert [round(r["score"], 6) for r in out] == [0.1, 0.75]


def test_needs_a_checkpoint():
    try:
        AlignScoreScorer(None)
    except (ValueError, ImportError):
        return
    raise AssertionError("AlignScoreScorer(None) should refuse to run")
