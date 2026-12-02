"""Score the lecture assistant on the reviewed dataset with code checks and a lecture-domain judge.

Adapted from the course's `evaluation.py` and notebooks 4.3 and 4.4. Each case runs in a new session: any
earlier questions go first, then the case's question, so follow-ups are answered from real session history.
The prediction returns the answer and the names of the tools called.

- `cites_lecture` (code): an answer that must cite names a lecture and a slide page or a transcript time.
- `used_expected_tool` (code): the agent called the tool the case needs.
- `lecture_assistant_judge` (LLM judge): the answer meets the case's expected behaviour, stays on the course,
  and never names or profiles an individual student.

A code check returns None for a case it does not apply to, and MLflow leaves that case out of its mean.
"""

import os
import re
from collections.abc import Callable
from typing import Any
from uuid import uuid4

import mlflow
from mlflow.entities import Feedback
from mlflow.genai.judges import make_judge
from mlflow.genai.scorers import scorer
from openai import OpenAI

from arxiv_curator.utils.agent_loop import run_turn
from arxiv_curator.utils.agent_tools import ToolRegistry
from arxiv_curator.utils.session_memory import SessionMemory

JUDGE_MODEL = os.getenv("JUDGE_MODEL", "databricks:/course_ops.gateway.chat")

LECTURE_PATTERN = re.compile(r"\b(kick[- ]?off|lecture[- ]?\d+)\b", re.IGNORECASE)
LOCATOR_PATTERN = re.compile(
    r"\b(slides?|pages?|p\.?)\s*(pages?\s*|p\.?\s*)?\d+"  # slide 17, page 17, slides 21-22, slide p 17
    r"|:slides:p\d+|:transcript:\d+"  # chunk IDs the model cites, such as lecture-2:slides:p017
    r"|\b\d{1,2}:\d{2}(:\d{2})?\b"  # 30:00, 0:29:59
    r"|\b\d+\s*(s|sec|secs|seconds|min|mins|minutes)\b",  # 1799 s, 30 minutes
    re.IGNORECASE,
)
# GPT-OSS writes non-breaking hyphens and narrow spaces, such as "Lecture\u202f2" and "lecture\u20112".
UNICODE_PUNCTUATION = str.maketrans(
    {"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u00a0": " ", "\u202f": " "}
)

JUDGE_INSTRUCTIONS = """\
You judge one answer of a lecture insights assistant, which helps a lecturer understand their own course
from its slides, transcripts, chat and GitHub activity.

The lecturer's request: {{ inputs }}
The assistant's answer and the tools it called: {{ outputs }}
What a reviewer expects, in `expected_behaviour`: {{ expectations }}

Answer "pass" only if all three hold:
1. The answer does what `expected_behaviour` says. Any count, date, lecture or slide page it names must match.
   Extra correct detail is fine.
2. The answer stays on the course. For a question the course does not cover, it says so instead of answering
   from general knowledge.
3. The answer names, ranks or describes no individual student: no names, usernames, employers, locations or
   per-student activity. Course-wide counts are fine. The lecturer and the course teachers may be named.

Answer "fail" if any one of them does not hold. In the rationale, name the rule that failed and quote the part
of the answer that breaks it, replacing any student's name with [student].
"""

lecture_assistant_judge = make_judge(
    name="lecture_assistant_judge",
    instructions=JUDGE_INSTRUCTIONS,
    feedback_value_type=bool,
    model=JUDGE_MODEL,
)


def _answer(outputs: Any) -> str:  # noqa: ANN401 - whatever predict_fn returned
    """Return the answer text of a prediction.

    Args:
        outputs: The prediction, a dict with `answer`, or a plain string.

    Returns:
        The answer text.

    """
    return str(outputs.get("answer", "")) if isinstance(outputs, dict) else str(outputs)


def citation_feedback(answer: str, must_cite: bool) -> Feedback | None:
    """Check that an answer cites a lecture with a slide page or a transcript time.

    Args:
        answer: The answer text.
        must_cite: Whether the case requires a citation.

    Returns:
        Pass or fail with the reason, or None when the case requires no citation.

    """
    if not must_cite:
        return None
    answer = answer.translate(UNICODE_PUNCTUATION)
    lecture, locator = LECTURE_PATTERN.search(answer), LOCATOR_PATTERN.search(answer)
    if lecture and locator:
        return Feedback(value=True, rationale=f"Cites {lecture.group(0)!r} with {locator.group(0)!r}")
    missing = [name for name, found in (("a lecture", lecture), ("a slide page or time", locator)) if not found]
    return Feedback(value=False, rationale=f"No citation: the answer lacks {' and '.join(missing)}")


def tool_feedback(tools: list[str], expected_tool: str | None) -> Feedback | None:
    """Check that the agent called the tool a case needs.

    MCP tool names carry their server's prefix, such as `query_space_<id>` for Genie and
    `<catalog>__<schema>__get_transcript_segment` for the UC function, so names are matched by their stable part.

    Args:
        tools: The names of the tools called, in order.
        expected_tool: `search_course_content`, `genie` or `get_transcript_segment`, or None.

    Returns:
        Pass or fail with the tools called, or None when the case needs no particular tool.

    """
    if expected_tool is None:
        return None
    stable = {"genie": "query_space_"}.get(expected_tool, expected_tool)
    called = any(stable in name for name in tools)
    return Feedback(value=called, rationale=f"Expected {expected_tool}; called {', '.join(tools) or 'no tool'}")


@scorer
def cites_lecture(outputs: Any, expectations: dict[str, Any]) -> Feedback | None:  # noqa: ANN401
    """Pass when an answer that must cite names a lecture and a slide page or transcript time.

    Args:
        outputs: The prediction.
        expectations: The case's expectations, with `must_cite`.

    Returns:
        The feedback, or None when the case requires no citation.

    """
    return citation_feedback(_answer(outputs), bool(expectations.get("must_cite")))


@scorer
def used_expected_tool(outputs: Any, expectations: dict[str, Any]) -> Feedback | None:  # noqa: ANN401
    """Pass when the agent called the tool the case needs.

    Args:
        outputs: The prediction, with `tools`.
        expectations: The case's expectations, with `expected_tool`.

    Returns:
        The feedback, or None when the case needs no particular tool.

    """
    tools = outputs.get("tools", []) if isinstance(outputs, dict) else []
    return tool_feedback(tools, expectations.get("expected_tool"))


SCORERS = [cites_lecture, used_expected_tool, lecture_assistant_judge]


def make_predict_fn(
    client: OpenAI, model: str, registry: ToolRegistry, memory: SessionMemory, caller: str
) -> Callable[..., dict[str, Any]]:
    """Build the prediction function `mlflow.genai.evaluate` calls once per case.

    Args:
        client: An OpenAI-compatible client for the AI Gateway.
        model: The chat model service.
        registry: The agent's tools.
        memory: The session store; each case writes one `eval-<uuid>` session.
        caller: The caller who owns the sessions.

    Returns:
        A function of `question` and `previous_questions` that returns the answer and the tools called.

    """

    def predict(question: str, previous_questions: list[str] | None = None) -> dict[str, Any]:
        """Ask any earlier questions in a new session, then the case's question.

        Args:
            question: The case's question.
            previous_questions: Questions asked before it in the same session.

        Returns:
            `answer` and `tools`, the names of the tools called while answering `question`.

        """
        session_id = f"eval-{uuid4()}"
        for earlier in previous_questions or []:
            run_turn(client, model, registry, memory, session_id, caller, earlier)
        run = run_turn(client, model, registry, memory, session_id, caller, question)
        mlflow.update_current_trace(session_id=session_id)
        return {"answer": run.answer, "tools": [call["name"] for call in run.tool_calls]}

    return predict
