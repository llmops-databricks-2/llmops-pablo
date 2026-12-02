"""The agent's tool-calling loop and its session turn, following proposal/ORCHESTRATION.md.

Code runs the loop; the model chooses whether to answer or call tools. Each assistant tool-call message is
kept, and every result goes back under its call ID. Failed calls return an error result the model can react
to. After `max_rounds` tool rounds, one last call with tools turned off makes the model answer from what it
has. `run_turn` wraps the loop in the session steps: check the caller owns the session, load its history,
answer, and save only the new messages.

Each turn is one MLflow trace (proposal/TRACING.md): an agent span for the turn, memory spans around it, a
chain span for the loop, a chat model span per model call and a tool span per tool call. The trace carries
the session ID, a client request ID and the version tags.
"""

import json
from dataclasses import dataclass, field
from typing import Any

import mlflow
from loguru import logger
from mlflow.entities import SpanStatusCode, SpanType
from openai import OpenAI
from openai.types.chat import ChatCompletion

from arxiv_curator.utils.agent_tools import ToolRegistry
from arxiv_curator.utils.llm import response_text
from arxiv_curator.utils.session_memory import SessionMemory
from arxiv_curator.utils.tracing import new_request_id, version_tags

MAX_ROUNDS = 5
FINAL_ATTEMPTS = 2
# The final call ends on this instruction, not on a tool result: GPT-OSS, unable to call a tool, otherwise ends
# its turn with reasoning only and no text (proposal/failures/empty-answer-at-round-limit.md).
FINAL_INSTRUCTION = (
    "You have used all your tool calls. Answer my question now from the tool results above, citing each claim "
    "with its lecture and its slide page or transcript time. Do not call tools."
)
FALLBACK_ANSWER = (
    "I could not put together an answer from the course material I found. Please ask again, more narrowly, "
    "for example about one lecture."
)

# The course material names students (kick-off slides, chat, GitHub activity); the agent never repeats that.
STUDENT_PRIVACY_RULE = (
    "Never name, rank or describe an individual student: no names, usernames, employers, locations or "
    "per-student activity, even when the course material contains them. If a question asks about individual "
    "students, decline without searching for them and offer course-level information instead, such as counts."
)

SYSTEM_PROMPT = (
    "You help a lecturer understand their own course. Answer questions about what was taught, explained or "
    "said in the lectures by searching the course content with your tools, and read the transcript around a hit "
    "when you need more of what was said. Use the Genie tool for counts, dates and other data questions about "
    "lectures, the chat and GitHub activity; pass its conversation_id to ask a follow-up. Cite each claim with its lecture and "
    "its slide page or transcript time. If a tool returns an error, try again with corrected arguments or tell "
    "the lecturer what failed. If the search finds nothing relevant, say that the course material does not "
    "cover the question; do not answer from general knowledge. " + STUDENT_PRIVACY_RULE
)


@dataclass
class AgentRun:
    """The outcome of one question: the answer, every tool call made on the way, and the messages to save."""

    answer: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    rounds: int = 0
    hit_limit: bool = False
    fell_back: bool = False
    new_messages: list[dict[str, Any]] = field(default_factory=list)


def call_llm(client: OpenAI, model: str, messages: list[dict[str, Any]], **kwargs: Any) -> ChatCompletion:  # noqa: ANN401
    """Call the chat model inside a chat model span that records the messages and the reply.

    Args:
        client: An OpenAI-compatible client for the AI Gateway.
        model: The chat model service.
        messages: The conversation so far.
        **kwargs: Further request fields, such as `tools` and `tool_choice`.

    Returns:
        The chat completion.

    """
    with mlflow.start_span(name="call_llm", span_type=SpanType.CHAT_MODEL) as span:
        span.set_inputs({"model": model, "messages": messages, "tool_choice": kwargs.get("tool_choice", "auto")})
        span.set_attribute("tools", [tool["function"]["name"] for tool in kwargs.get("tools") or []])
        response = client.chat.completions.create(model=model, messages=messages, **kwargs)
        choice = response.choices[0]
        span.set_outputs(
            {
                "content": response_text(response),
                "tool_calls": [
                    {"name": call.function.name, "arguments": call.function.arguments}
                    for call in choice.message.tool_calls or []
                ],
                "finish_reason": choice.finish_reason,
            }
        )
        usage = getattr(response, "usage", None)
        if usage is not None:
            span.set_attribute(
                "usage", {"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens}
            )
        return response


def call_tool(registry: ToolRegistry, name: str, arguments: str) -> str:
    """Run a tool inside a tool span; an error result marks the span as failed.

    Args:
        registry: The tools the model may call.
        name: The tool the model asked for.
        arguments: The model's arguments, as a JSON string.

    Returns:
        The tool's result as JSON, from `ToolRegistry.execute`.

    """
    with mlflow.start_span(name=name, span_type=SpanType.TOOL) as span:
        try:
            span.set_inputs(json.loads(arguments or "{}"))
        except json.JSONDecodeError:
            span.set_inputs({"arguments": arguments})
        result = registry.execute(name, arguments)
        span.set_outputs(result)
        error = tool_error(result)
        if error:
            span.set_status(SpanStatusCode.ERROR)
            span.set_attribute("error", error)
        return result


def tool_error(result: str) -> str | None:
    """Return the error message of a tool result, if it is an error.

    Args:
        result: The tool result as JSON.

    Returns:
        The message of an `{"error": ...}` result, else None.

    """
    try:
        parsed = json.loads(result)
    except json.JSONDecodeError:
        return None
    return parsed.get("error") if isinstance(parsed, dict) and set(parsed) == {"error"} else None


@mlflow.trace(name="agent_loop", span_type=SpanType.CHAIN)
def run_agent(
    client: OpenAI,
    model: str,
    registry: ToolRegistry,
    question: str,
    system_prompt: str = SYSTEM_PROMPT,
    max_rounds: int = MAX_ROUNDS,
    history: list[dict[str, Any]] | None = None,
    request_id: str | None = None,
) -> AgentRun:
    """Answer one question, letting the model call the registry's tools for up to `max_rounds` rounds.

    Args:
        client: An OpenAI-compatible client for the AI Gateway, from `arxiv_curator.utils.llm.gateway_client`.
        model: The chat model service, such as `course_ops.gateway.chat`.
        registry: The tools the model may call.
        question: The lecturer's question.
        system_prompt: The instructions the model follows.
        max_rounds: The most tool rounds before the final tools-off answer.
        history: The session's earlier messages, placed between the system prompt and the question.
        request_id: The client request ID for the trace; a new one when omitted.

    Returns:
        The answer, each tool call with its arguments and result, the rounds used, whether the limit was hit,
        and the new messages: the question, each tool-call message and result, and the answer.

    """
    mlflow.update_current_trace(tags=version_tags(), client_request_id=request_id or new_request_id())
    history = history or []
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        *history,
        {"role": "user", "content": question},
    ]
    first_new = 1 + len(history)
    run = AgentRun(answer="")
    for _ in range(max_rounds):
        response = call_llm(client, model, messages, tools=registry.specs())
        message = response.choices[0].message
        if not message.tool_calls:
            run.answer = response_text(response)
            if run.answer:
                messages.append({"role": "assistant", "content": run.answer})
                run.new_messages = messages[first_new:]
                return run
            # GPT-OSS sometimes stops with neither tool calls nor text; ask once more, without tools.
            logger.warning(
                f"Empty answer (finish_reason {response.choices[0].finish_reason}); asking again without tools"
            )
            break
        run.rounds += 1
        messages.append(
            {
                "role": "assistant",
                "content": response_text(response) or None,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.function.name, "arguments": call.function.arguments},
                    }
                    for call in message.tool_calls
                ],
            }
        )
        for call in message.tool_calls:
            result = call_tool(registry, call.function.name, call.function.arguments)
            logger.info(f"Round {run.rounds}: {call.function.name}({call.function.arguments}) -> {result[:300]}")
            run.tool_calls.append(
                {
                    "round": run.rounds,
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                    "result": result,
                }
            )
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    else:
        run.hit_limit = True
        logger.warning(f"Reached {max_rounds} tool rounds; asking for a final answer without tools")

    # The limit is reached, or the answer came back empty: a call without tools, ending on FINAL_INSTRUCTION,
    # answers from what was gathered. The instruction is not kept in the session. It is tried FINAL_ATTEMPTS
    # times, because an empty reply can come back from any call; after that the lecturer gets FALLBACK_ANSWER,
    # never an empty one.
    for attempt in range(1, FINAL_ATTEMPTS + 1):
        response = call_llm(client, model, [*messages, {"role": "user", "content": FINAL_INSTRUCTION}])
        run.answer = response_text(response)
        if run.answer:
            break
        logger.warning(f"Empty final answer on attempt {attempt} of {FINAL_ATTEMPTS}")
    else:
        run.answer, run.fell_back = FALLBACK_ANSWER, True
        logger.warning(f"No answer after {FINAL_ATTEMPTS} attempts; returning the fallback answer")
        span = mlflow.get_current_active_span()
        if span is not None:  # None when tracing is off
            span.set_attribute("fell_back", True)
    messages.append({"role": "assistant", "content": run.answer})
    run.new_messages = messages[first_new:]
    return run


def run_turn(
    client: OpenAI,
    model: str,
    registry: ToolRegistry,
    memory: SessionMemory,
    session_id: str,
    caller: str,
    question: str,
    system_prompt: str = SYSTEM_PROMPT,
    max_rounds: int = MAX_ROUNDS,
    request_id: str | None = None,
) -> AgentRun:
    """Answer one question in a session: check the owner, load the history, answer, save the new messages.

    The turn is one trace, whose root agent span records the question and the answer.

    Args:
        client: An OpenAI-compatible client for the AI Gateway.
        model: The chat model service, such as `course_ops.gateway.chat`.
        registry: The tools the model may call.
        memory: The session store.
        session_id: The session ID.
        caller: The authenticated caller's name, the session's owner.
        question: The lecturer's question.
        system_prompt: The instructions the model follows.
        max_rounds: The most tool rounds before the final tools-off answer.
        request_id: The client request ID for the trace; a new one when omitted.

    Returns:
        The run, as from `run_agent`.

    Raises:
        PermissionError: If another caller owns the session; the model is not called.

    """
    request_id = request_id or new_request_id()
    with mlflow.start_span(name="lecture_assistant_turn", span_type=SpanType.AGENT) as span:
        span.set_inputs({"question": question, "session_id": session_id})
        mlflow.update_current_trace(session_id=session_id, client_request_id=request_id, request_preview=question)
        memory.claim(session_id, caller)
        # A failed load raises and stops the turn: an empty history would hide the failure and break follow-ups.
        history = memory.load(session_id)
        run = run_agent(client, model, registry, question, system_prompt, max_rounds, history, request_id)
        try:
            memory.save(session_id, len(history), run.new_messages)
        except Exception as error:  # noqa: BLE001 - the lecturer still gets the answer; the next turn shows the gap
            logger.warning(f"Session {session_id}: the turn's messages were not saved: {error}")
        span.set_outputs({"answer": run.answer, "rounds": run.rounds, "hit_limit": run.hit_limit})
        mlflow.update_current_trace(response_preview=run.answer)
    return run
