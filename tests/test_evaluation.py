"""Tests for the evaluation's code checks, without a model or a workspace."""

import pytest

from arxiv_curator.utils.evaluation import citation_feedback, cites_lecture, tool_feedback, used_expected_tool


@pytest.mark.parametrize(
    "answer",
    [
        "Chunk sizes trade recall for precision (Lecture 2, slide 17).",
        "See lecture-2, slide page 17.",
        "The kick-off covered it on slides 19-23.",
        "In lecture 2 at 30:00 the lecturer explained why chunking matters.",
        "At 1799 s in lecture-2 the lecturer said chunks should be compact.",
        "Lecture 1, page 12, describes provisioned throughput.",
        # Formats GPT-OSS produced in the first evaluation run.
        "Keep context at boundaries\u3010lecture\u20112:slides:p017\u3011.",
        "| Lecture\u202f2 | **Slide\u202fp\u202f17** |",
        "as the lecturer said\u3010kick\u2011off:slides:p020\u3011",
        "In lecture\u202f1 the instructor explained it\u3010lecture-1:transcript:0029\u3011",
    ],
)
def test_a_lecture_with_a_page_or_time_is_a_citation(answer: str) -> None:
    """A lecture named together with a slide page or a transcript time passes."""
    assert citation_feedback(answer, must_cite=True).value is True


@pytest.mark.parametrize(
    ("answer", "missing"),
    [
        ("Chunk sizes trade recall for precision, see slide 17.", "a lecture"),
        ("Lecture 2 discussed chunk sizes.", "a slide page or time"),
        ("Chunk sizes trade recall for precision.", "a lecture and a slide page or time"),
    ],
)
def test_a_missing_lecture_or_locator_fails(answer: str, missing: str) -> None:
    """An answer without a lecture, or without a page or time, fails and says what is missing."""
    feedback = citation_feedback(answer, must_cite=True)
    assert feedback.value is False
    assert missing in feedback.rationale


def test_a_case_without_a_citation_requirement_is_skipped() -> None:
    """A case that needs no citation is left out of the mean."""
    assert citation_feedback("Three lectures so far.", must_cite=False) is None


@pytest.mark.parametrize(
    ("tools", "expected", "value"),
    [
        (["search_course_content"], "search_course_content", True),
        (["query_space_01f1e356"], "genie", True),
        (["llmops_dev__pablo__get_transcript_segment"], "get_transcript_segment", True),
        (["search_course_content"], "genie", False),
        ([], "search_course_content", False),
    ],
)
def test_tool_feedback(tools: list[str], expected: str, value: bool) -> None:
    """MCP tools match by their stable name; a missing tool fails."""
    assert tool_feedback(tools, expected).value is value


def test_no_expected_tool_is_skipped() -> None:
    """A case that needs no particular tool is left out of the mean."""
    assert tool_feedback(["search_course_content"], None) is None


def test_scorers_read_the_prediction_and_expectations() -> None:
    """The registered scorers take the prediction dict and the case's expectations."""
    outputs = {"answer": "Lecture 2, slide 17.", "tools": ["search_course_content"]}
    expectations = {"must_cite": True, "expected_tool": "search_course_content"}
    assert cites_lecture(outputs=outputs, expectations=expectations).value is True
    assert used_expected_tool(outputs=outputs, expectations=expectations).value is True
