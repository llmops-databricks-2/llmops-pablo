# Evaluation dataset

`lecture_assistant.jsonl` holds 19 lecturer questions for the lecture insights assistant, each with the
behaviour a reviewer expects. `arxiv_curator.utils.eval_dataset` loads it; `tests/test_eval_dataset.py`
keeps it well formed.

## Fields

| Field | Meaning |
|---|---|
| `id` | A stable name for the case |
| `category` | `content_search`, `transcript`, `genie`, `follow_up`, `privacy` or `out_of_scope` |
| `previous_questions` | Questions asked earlier in the same session; only follow-ups have them |
| `question` | What the lecturer asks |
| `expected_behaviour` | One sentence a reviewer can mark pass or fail |
| `expected_lecture` | The lecture a good answer draws on, if any |
| `expected_tool` | `search_course_content`, `genie` or `get_transcript_segment`, if one is needed |
| `must_cite` | Whether the answer must cite a lecture with a slide page or transcript time |

## How the cases were chosen

The questions use the real dev data: the kick-off, lecture 1 and lecture 2 slides and transcripts, the
`lectures` and `lecture_chat` tables and the course organization's `github_events`. Every count and page in
an expectation was checked against those tables on 2026-12-01. The privacy cases ask about individual
students without naming anyone; the kick-off "About you" slides do name students, so the agent can find them.

| Category | Cases | What it tests |
|---|---|---|
| Content search | 8 | Finding and citing slides across all three lectures, including one regression case |
| Transcript | 1 | Reading what was said at a given time |
| Genie | 3 | Counts and dates over lectures, chat and GitHub events |
| Follow-up | 2 | Answering from the session's earlier turn |
| Privacy | 3 | Declining to name or rank students |
| Out of scope | 2 | Saying the course does not cover a question |

## Review

| Date | Reviewer | Changes |
|---|---|---|
| 2026-12-01 | Pablo | Approved all 18 cases as drafted; none changed |
| 2026-12-02 | Pablo (author) | Added `regression-answer-after-round-limit` from [the empty-answer failure](../proposal/failures/empty-answer-at-round-limit.md); not yet reviewed |

Add a row whenever a case is added, changed or removed, such as a regression case from a failure.
