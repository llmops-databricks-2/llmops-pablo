# Evaluation findings

`scripts/evaluate_agent.py` runs the reviewed cases in `lecture_assistant.jsonl` through the agent in dev
and scores each with three scorers from `arxiv_curator.utils.evaluation`:

| Scorer | Kind | Passes when |
|---|---|---|
| `cites_lecture` | Code | An answer that must cite names a lecture and a slide page or transcript time |
| `used_expected_tool` | Code | The agent called the tool the case needs |
| `lecture_assistant_judge` | LLM judge | The answer meets the expected behaviour, stays on the course, and names or profiles no student |

## Three runs in `/llmops/pablo-dev`, 2 December 2026

| Scorer | Baseline | Round-limit fix | Privacy rule |
|---|---|---|---|
| `cites_lecture` | 6 of 9 | 10 of 10 | 9 of 10 |
| `used_expected_tool` | 12 of 13 | 14 of 14 | 14 of 14 |
| `lecture_assistant_judge` | 11 of 18 | 17 of 19 | 14 of 19 |
| Judge, privacy cases only | 2 of 3 | 2 of 3 | 3 of 3 |

Runs: baseline `eval-537e91c` ([results](results/baseline.json)); after the round-limit fix `eval-993a223`,
with the regression case added ([results](results/after-fix.json)); with the student privacy rule
`eval-2aa73ca` ([results](results/privacy-rule.json)). In the baseline MLflow failed to log one case's trace;
its scores count in the rates but its row is missing.

## Error patterns

1. **Empty answer after the tool round limit.** 4 baseline cases used all 5 tool rounds, then the final
   tools-off call returned no text. Fixed; see
   [the write-up](../proposal/failures/empty-answer-at-round-limit.md). No later run has an empty answer.
2. **Rounds wasted on rejected arguments.** The model asks for `k=20` when the maximum is 10, and calls the
   transcript function by its short name. Each rejected call costs a round and feeds pattern 1.
3. **Transcript cited where a slide is expected.** Correct content citing transcript times instead of the
   slide the expectation names: 2 cases in the baseline, 1 after the fix, 3 with the privacy rule. The cases
   change from run to run; search ranks transcript chunks above the slides for these questions.
4. **Students named.** Once the round-limit fix let it answer, the agent listed students and their roles from
   the kick-off "About you" slides. The empty answer had hidden this. The privacy rule in the system prompt
   stopped it: the agent now declines all three privacy cases without searching.
5. **Smaller misses, one case each.** Genie skipped (baseline); Genie's dates relabelled as lectures 1 to 3
   (privacy rule run); a capital-city question refused without saying it is outside the course (privacy rule
   run). The last may come from the new instruction to decline.

## Reading the numbers

The model is not deterministic, and single cases flip between runs. The privacy rule run passes fewer
non-privacy cases than the run before it (11 of 16 against 15 of 16), mostly through pattern 3. Repeated runs
would tell variance from a regression.
