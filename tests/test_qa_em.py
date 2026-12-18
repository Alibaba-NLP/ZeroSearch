import runpy
from pathlib import Path


scorer = runpy.run_path(str(Path(__file__).resolve().parents[1] / "verl/utils/reward_score/qa_em.py"))
compute_score = scorer["compute_score"]


def test_unfinished_response_returns_both_reward_components():
    prompt = "Respond with <answer>your answer</answer>."
    truth = {"target": ["Paris"]}
    assert compute_score(prompt + " Still thinking", truth) == (0, 0)
    assert compute_score(prompt + " <answer>Paris</answer>", truth) == (1, 1)


def test_empty_alias_does_not_match_every_prediction():
    text = "<answer>example</answer> <answer>Berlin</answer>"
    assert compute_score(text, {"target": ["", "Paris"]}) == (0, 0)
    assert compute_score(text, {"target": ["the", "Berlin"]}) == (1, 1)
    assert compute_score(text, {"target": []}) == (0, 0)
    assert scorer["compute_score_subem"](text, {"target": ["the"]}) == 0
