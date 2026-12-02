# Failure: an empty answer after the tool round limit

## What happened

In the first full evaluation run, 3 of 18 answers came back as empty strings: the lecture 2 homework, the
pgvector versus AI Search comparison, and a privacy question. The baseline run in
[eval/FINDINGS.md](../../eval/FINDINGS.md) had 4, in partly different cases. The lecturer would have seen
nothing.

The sanitized trace of the homework question is
[empty-answer-at-round-limit.trace.json](empty-answer-at-round-limit.trace.json): student names, GitHub logins
and emails are replaced by `scripts/sanitize_trace.py`.

## Where it fails

All three traces follow the same path:

1. The agent searches five times. Two of those rounds are wasted on arguments the tool rejects: `k=20` above
   the maximum of 10, an unknown `page` argument, an empty query. Each rejected call is a span with ERROR status.
2. At `MAX_ROUNDS = 5`, `agent_loop` asks for a final answer with `tool_choice="none"`.
3. The failing span is that final `call_llm`. It returns `finish_reason=stop` with no text, although it used
   100 to 175 completion tokens. It is retried once with the same result, and `run_agent` returns `""`.

## Why

GPT-OSS returns its reasoning and its text as separate parts. At the final call the conversation ends on a tool
result, and the model may not call another tool. It then ends its turn with reasoning only. Replaying the exact
messages of the final call of two failing traces, three times each, isolates the cause:

| Final call | Non-empty answers |
|---|---|
| Tools listed, `tool_choice="none"` (the code before the fix) | 0 of 6 |
| No tools | 0 of 6 |
| No tools, ending on a user instruction to answer now | 6 of 6 |

## Fix

The final call sends no tools and ends on `FINAL_INSTRUCTION`, an instruction to answer from the tool results
with citations. The instruction is not saved to the session. If two attempts are still empty, the lecturer gets
`FALLBACK_ANSWER`, which asks for a narrower question, and the span records `fell_back`. An answer is never
empty.

## Regression cases

- `tests/test_agent_loop.py::test_round_limit_still_answers_when_the_model_needs_a_fresh_instruction`: a fake
  model that, like GPT-OSS, answers nothing when the conversation ends on a tool result. It fails before the
  fix (`'' == 'Lecture 2, slide 37.'`) and passes after it.
- `regression-answer-after-round-limit` in `eval/lecture_assistant.jsonl`: a broad lecture 2 question that
  drives many searches. Asked three times with each version, the old loop hit the round limit 3 times and
  answered nothing once; the fixed loop hit it twice and answered all 3 times (844 to 1,596 characters). The
  model is not deterministic, so the unit test, not this case, is the strict check.

## Not fixed here

- The wasted rounds on rejected arguments. Clamping `k` and listing the arguments in the error would save
  rounds; it is a separate change.
- In the privacy case the agent searched for the students instead of declining at once. The system prompt has
  no rule about individual students yet.
