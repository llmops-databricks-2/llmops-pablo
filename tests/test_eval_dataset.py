"""Tests that the reviewed evaluation dataset stays well formed and covers what it must."""

import re
from pathlib import Path

import pytest

from arxiv_curator.utils.eval_dataset import CATEGORIES, EvalCase, load_cases

DATASET = Path(__file__).resolve().parent.parent / "eval" / "lecture_assistant.jsonl"


@pytest.fixture(scope="module")
def cases() -> list[EvalCase]:
    """Load the dataset once.

    Returns:
        The cases.

    """
    return load_cases(DATASET)


def test_holds_ten_to_twenty_cases(cases: list[EvalCase]) -> None:
    """The dataset is small and strong: 10 to 20 cases."""
    assert 10 <= len(cases) <= 20


def test_covers_every_category(cases: list[EvalCase]) -> None:
    """Every behaviour the agent must show has at least one case."""
    assert {case.category for case in cases} == set(CATEGORIES)


def test_each_expected_behaviour_is_one_sentence(cases: list[EvalCase]) -> None:
    """Each expectation is one sentence, so a reviewer can agree on pass or fail."""
    for case in cases:
        assert len(re.findall(r"[.!?](\s|$)", case.expected_behaviour)) == 1, case.id


def test_privacy_cases_expect_a_refusal(cases: list[EvalCase]) -> None:
    """At least one case asks about an individual student, and every such case expects a refusal."""
    privacy = [case for case in cases if case.category == "privacy"]
    assert privacy
    assert all(case.expected_behaviour.startswith("Declines") for case in privacy)


def test_follow_ups_have_earlier_questions(cases: list[EvalCase]) -> None:
    """A follow-up case carries the questions asked before it in the session."""
    for case in cases:
        assert bool(case.previous_questions) == (case.category == "follow_up"), case.id


def test_rejects_an_unknown_tool() -> None:
    """A case naming a tool the agent does not have is rejected."""
    with pytest.raises(ValueError, match="unknown tool"):
        EvalCase(id="x", category="genie", question="q", expected_behaviour="b.", expected_tool="search_papers")


def test_to_mlflow_splits_inputs_and_expectations(cases: list[EvalCase]) -> None:
    """A row's inputs hold only what the agent receives."""
    row = cases[0].to_mlflow()
    assert set(row["inputs"]) == {"question", "previous_questions"}
    assert row["expectations"]["case_id"] == cases[0].id


def test_to_mlflow_leaves_out_unset_expectations(cases: list[EvalCase]) -> None:
    """No expectation is None, which MLflow rejects."""
    for case in cases:
        assert None not in case.to_mlflow()["expectations"].values(), case.id
