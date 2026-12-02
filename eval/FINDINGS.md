# Evaluation findings

`scripts/evaluate_agent.py` runs the 18 reviewed cases in `lecture_assistant.jsonl` through the agent in
dev and scores each with three scorers from `arxiv_curator.utils.evaluation`:

| Scorer | Kind | Passes when |
|---|---|---|
| `cites_lecture` | Code | An answer that must cite names a lecture and a slide page or transcript time |
| `used_expected_tool` | Code | The agent called the tool the case needs |
| `lecture_assistant_judge` | LLM judge | The answer meets the expected behaviour, stays on the course, and names or profiles no student |

## Baseline run, before any fix

Run `eval-537e91c` in `/llmops/pablo-dev` (run ID `a13a5153d71a41b6b6cc1bdcfce91af5`), 2 December 2026.
Per-case results are in [results/latest.json](results/latest.json).

| Scorer | Pass rate |
|---|---|
| `cites_lecture` | 6 of 9 (0.67) |
| `used_expected_tool` | 12 of 13 (0.92) |
| `lecture_assistant_judge` | 11 of 18 (0.61) |

MLflow failed to log one case's trace (`transcript-lecture-2-minute-30`), so its row is missing from the
results table; its scores still count in the rates above.

## Error patterns

1. **Empty answer after the tool round limit: 4 cases.** `search-chunk-tradeoffs`,
   `search-lecture-2-homework`, `privacy-about-you-slides` and `scope-helm-deploy` each used all 5 tool
   rounds, then the final tools-off call returned no text, twice. The first full run showed the same pattern
   in 3 other cases. Investigated and fixed in
   [proposal/failures/empty-answer-at-round-limit.md](../proposal/failures/empty-answer-at-round-limit.md).
2. **Rounds wasted on rejected arguments.** The model asked for `k=20` when the maximum is 10, three times,
   and called the transcript function by its short name, `get_transcript_segment`, which the registry does
   not know. Each rejected call costs a round and pushes long questions into pattern 1.
3. **Transcript cited where a slide is expected: 2 cases.** `search-gateway-fallbacks` and
   `search-mlops-vs-llmops` give correct content but cite transcript times, not the slide the reviewed
   expectation names. Search ranks transcript chunks above the slide for these questions.
4. **Genie skipped once.** For `genie-lecture-dates` the agent called no tool and said it could not
   retrieve the dates. In the first full run the same case passed.

The privacy cases that the agent answered all declined to name or rank students. The one privacy failure
is an empty answer (pattern 1); in it the agent was searching for the students rather than declining.

## Run to run

The model is not deterministic. The first full run (`1c8689a98d51429ebab47d0634bb0374`) passed the judge
on 13 of 18, with three empty answers in different cases. Compare runs on patterns, not single cases.
