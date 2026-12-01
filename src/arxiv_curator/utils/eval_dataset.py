"""Load the lecture assistant's reviewed evaluation dataset, `eval/lecture_assistant.jsonl`.

Each line is one case: a lecturer's question, any earlier questions in the same session, and the behaviour a
reviewer expects, in one sentence. `expected_tool` names the tool a good answer needs, by its stable name:
`search_course_content`, `genie` or `get_transcript_segment`. `must_cite` marks answers that must cite a
lecture and a slide page or transcript time. `eval/README.md` records the review.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CATEGORIES = ("content_search", "transcript", "genie", "follow_up", "privacy", "out_of_scope")
TOOLS = ("search_course_content", "genie", "get_transcript_segment")
DEFAULT_PATH = Path("eval/lecture_assistant.jsonl")


@dataclass(frozen=True)
class EvalCase:
    """One reviewed case of the evaluation dataset."""

    id: str
    category: str
    question: str
    expected_behaviour: str
    previous_questions: list[str] = field(default_factory=list)
    expected_lecture: str | None = None
    expected_tool: str | None = None
    must_cite: bool = False

    def __post_init__(self) -> None:
        """Check the case's fields.

        Raises:
            ValueError: If the category or tool is unknown, or a text field is empty.

        """
        if self.category not in CATEGORIES:
            raise ValueError(f"{self.id}: unknown category {self.category!r}")
        if self.expected_tool is not None and self.expected_tool not in TOOLS:
            raise ValueError(f"{self.id}: unknown tool {self.expected_tool!r}")
        if not self.question.strip() or not self.expected_behaviour.strip():
            raise ValueError(f"{self.id}: question and expected_behaviour must not be empty")

    def to_mlflow(self) -> dict[str, Any]:
        """Return the case as a row of `mlflow.genai.evaluate` data.

        Returns:
            `inputs` with the question and earlier questions, and `expectations` with the rest. MLflow rejects
            an expectation without a value, so unset ones are left out.

        """
        expectations = {
            "case_id": self.id,
            "category": self.category,
            "expected_behaviour": self.expected_behaviour,
            "expected_lecture": self.expected_lecture,
            "expected_tool": self.expected_tool,
            "must_cite": self.must_cite,
        }
        return {
            "inputs": {"question": self.question, "previous_questions": list(self.previous_questions)},
            "expectations": {key: value for key, value in expectations.items() if value is not None},
        }


def load_cases(path: Path = DEFAULT_PATH) -> list[EvalCase]:
    """Load and check every case of the dataset.

    Args:
        path: The JSONL file.

    Returns:
        The cases, in file order.

    Raises:
        ValueError: If a case is invalid or two cases share an ID.

    """
    cases = [EvalCase(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Case IDs must be unique")
    return cases
