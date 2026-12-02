"""Tests for the trace each agent turn records: its spans, session, request ID and version tags."""

from types import SimpleNamespace
from typing import Any

import mlflow
import pytest
from test_agent_loop import FakeClient, _registry, _response, _tool_call

from arxiv_curator.utils import tracing
from arxiv_curator.utils.agent_loop import run_agent, run_turn, tool_error
from arxiv_curator.utils.session_memory import SessionMemory
from arxiv_curator.utils.tracing import session_filter, trace_outline, version_tags


class FakeConnection:
    """Answers the session memory's SQL from a dict, enough for one claim, load and save."""

    def __init__(self, owners: dict[str, str]) -> None:
        self.owners = owners

    def __enter__(self) -> "FakeConnection":
        """Open the connection.

        Returns:
            The connection itself.

        """
        return self

    def __exit__(self, *args: object) -> None:
        """Close the connection.

        Args:
            *args: The exception details, if any.

        """

    def execute(self, sql: str, params: tuple) -> SimpleNamespace:
        """Run one of the session memory's statements.

        Args:
            sql: The statement.
            params: Its parameters.

        Returns:
            A cursor with `fetchone`, `fetchall` and `rowcount`.

        """
        if sql.startswith("INSERT INTO") and "sessions" in sql and "session_messages" not in sql:
            self.owners.setdefault(params[0], params[1])
        owner = self.owners.get(params[0])
        return SimpleNamespace(fetchone=lambda: (owner,), fetchall=lambda: [], rowcount=1)


def _memory() -> SessionMemory:
    """Build a session memory over a fake connection.

    Returns:
        The memory.

    """
    owners: dict[str, str] = {}
    cfg = SimpleNamespace(db_schema="pablo")
    return SessionMemory(cfg, w=None, connect_fn=lambda: FakeConnection(owners))  # type: ignore[arg-type]


def _last_trace() -> Any:  # noqa: ANN401 - an mlflow Trace
    """Return the trace the last agent call recorded.

    Returns:
        The trace.

    """
    mlflow.flush_trace_async_logging()
    return mlflow.get_trace(mlflow.get_last_active_trace_id())


def _turn(question: str, session_id: str, request_id: str | None = None) -> None:
    """Run one turn that calls the search tool once and then answers.

    Args:
        question: The question.
        session_id: The session ID.
        request_id: The client request ID, or None for a new one.

    """
    client = FakeClient(
        [
            _response(tool_calls=[_tool_call("c1", "search_course_content", '{"query": "rag"}')]),
            _response("Lecture 1, page 3."),
        ]
    )
    run_turn(
        client, "chat", _registry(), _memory(), session_id, "lecturer@example.com", question, request_id=request_id
    )


def test_a_turn_records_typed_spans_in_order() -> None:
    """The turn, memory, loop, model and tool each record one span of the expected type."""
    _turn("Where is RAG?", "s-spans")
    outline = trace_outline(_last_trace())
    assert [(span["name"], span["type"], span["parent"]) for span in outline["spans"]] == [
        ("lecture_assistant_turn", "AGENT", None),
        ("memory_claim", "GUARDRAIL", "lecture_assistant_turn"),
        ("memory_load", "MEMORY", "lecture_assistant_turn"),
        ("agent_loop", "CHAIN", "lecture_assistant_turn"),
        ("call_llm", "CHAT_MODEL", "agent_loop"),
        ("search_course_content", "TOOL", "agent_loop"),
        ("call_llm", "CHAT_MODEL", "agent_loop"),
        ("memory_save", "MEMORY", "lecture_assistant_turn"),
    ]


def test_a_turn_carries_session_request_and_version(monkeypatch: pytest.MonkeyPatch) -> None:
    """The trace holds the session ID, the caller's request ID and both version tags."""
    monkeypatch.setenv("GIT_SHA", "abc1234")
    monkeypatch.setenv("MODEL_VERSION", "7")
    _turn("Where is RAG?", "s-meta", request_id="req-fixed")
    outline = trace_outline(_last_trace())
    assert outline["session"] == "s-meta"
    assert outline["client_request_id"] == "req-fixed"
    assert outline["tags"] == {"git_sha": "abc1234", "model_version": "7"}


def test_the_caller_is_not_recorded() -> None:
    """The claim span keeps the session ID but not the caller's name."""
    _turn("Where is RAG?", "s-caller")
    claim = next(span for span in _last_trace().data.spans if span.name == "memory_claim")
    assert claim.inputs == {"session_id": "s-caller"}


def test_a_turn_works_with_tracing_off() -> None:
    """With tracing disabled, as in evaluate's first sample call, a turn still answers."""
    mlflow.tracing.disable()
    try:
        _turn("Where is RAG?", "s-off")
    finally:
        mlflow.tracing.enable()


def test_two_turns_share_one_session_filter() -> None:
    """One search by session finds both turns of a conversation and no other trace."""
    _turn("Where is RAG?", "s-two")
    _turn("Which page?", "s-two")
    _turn("Unrelated", "s-other")
    mlflow.flush_trace_async_logging()
    found = mlflow.search_traces(filter_string=session_filter("s-two"), return_type="list")
    assert len(found) == 2


def test_run_agent_alone_gets_a_request_id_and_version_tags() -> None:
    """Called without a session, as in evaluation, the loop still tags its trace and assigns a request ID."""
    run_agent(FakeClient([_response("Hello")]), "chat", _registry(), "Hi")
    outline = trace_outline(_last_trace())
    assert outline["client_request_id"].startswith("req-")
    assert set(outline["tags"]) == {"git_sha", "model_version"}
    assert outline["tags"]["git_sha"]


def test_a_tool_error_marks_its_span_failed() -> None:
    """An error result from a tool marks the tool span as an error, while the turn still answers."""
    client = FakeClient(
        [
            _response(tool_calls=[_tool_call("c1", "search_course_content", "{query: rag")]),
            _response("The search failed."),
        ]
    )
    run_agent(client, "chat", _registry(), "Where is RAG?")
    tool = next(span for span in trace_outline(_last_trace())["spans"] if span["type"] == "TOOL")
    assert tool["status"] == "ERROR"


def test_version_tags_fall_back_to_the_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without GIT_SHA and MODEL_VERSION, the tags come from git and the package."""
    monkeypatch.delenv("GIT_SHA", raising=False)
    monkeypatch.delenv("MODEL_VERSION", raising=False)
    monkeypatch.setattr(tracing, "_git_sha", lambda: "def5678-dirty")
    assert version_tags()["git_sha"] == "def5678-dirty"
    assert version_tags()["model_version"]


@pytest.mark.parametrize(
    ("result", "error"),
    [
        ('{"error": "Unknown tool: x"}', "Unknown tool: x"),
        ('[{"error": "x"}]', None),
        ('{"error": "x", "rows": 1}', None),
    ],
)
def test_tool_error(result: str, error: str | None) -> None:
    """Only a result that is exactly an error object counts as an error."""
    assert tool_error(result) == error
