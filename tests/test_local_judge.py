import pytest

from evals.runners.local_judge import _heuristic_judge


@pytest.mark.parametrize("prediction", ["", "  \n\t", " .;:, "])
def test_empty_prediction_does_not_pass_with_grounded_gold(prediction: str) -> None:
    result = _heuristic_judge(prediction, "blue", "Color is blue")
    assert result.correctness == 0.0
    assert result.grounding == 1.0
    assert result.decision == "fail"


@pytest.mark.parametrize("gold", ["", "  ", ".;:,"])
def test_empty_gold_does_not_imply_correctness(gold: str) -> None:
    result = _heuristic_judge("blue", gold, "Color is blue")
    assert result.correctness == 0.0
    assert result.grounding == 0.0
    assert result.decision == "fail"


def test_two_empty_answers_do_not_imply_correctness() -> None:
    result = _heuristic_judge("", "", "")
    assert result.correctness == 0.0
    assert result.grounding == 0.0
    assert result.decision == "fail"


@pytest.mark.parametrize(
    ("prediction", "gold", "citation", "correctness", "grounding", "decision"),
    [
        (" Blue. ", "blue", "Color is blue", 1.0, 1.0, "pass"),
        ("The answer is blue", "blue", "Color is blue", 1.0, 1.0, "pass"),
        ("blue", "light blue", "Color is light blue", 1.0, 1.0, "pass"),
        ("red", "blue", "Color is blue", 0.0, 1.0, "fail"),
        ("blue", "blue", "No evidence", 1.0, 0.0, "fail"),
    ],
)
def test_nonempty_answer_scoring_is_unchanged(
    prediction: str,
    gold: str,
    citation: str,
    correctness: float,
    grounding: float,
    decision: str,
) -> None:
    result = _heuristic_judge(prediction, gold, citation)
    assert result.correctness == correctness
    assert result.grounding == grounding
    assert result.decision == decision
