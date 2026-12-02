# Tracing

Where the agent's MLflow traces go and who can read them. The setup is `scripts/trace_setup.py`, with the
logic in `arxiv_curator.utils.trace_setup`.

## Where traces go

Each environment's experiment (`experiment_path` in `project_config.yml`) stores its traces in Unity Catalog,
in its own catalog and schema, with the table prefix `llmops`:

| Environment | Experiment | Trace tables |
|---|---|---|
| dev | `/llmops/pablo-dev` | `llmops_dev.pablo.llmops_*` |
| acc | `/llmops/pablo-acc` | `llmops_acc.pablo.llmops_*` |
| prd | `/llmops/pablo-prd` | `llmops_prd.pablo.llmops_*` |

MLflow writes spans, logs, metrics and annotations to four `llmops_otel_*` tables and reads them back through
the views `llmops_trace_unified` and `llmops_trace_metadata`. The script stops if an experiment already
stores its traces elsewhere: existing traces are never moved.

## What a request trace shows

Each agent turn is one trace (`arxiv_curator.utils.agent_loop`, helpers in `arxiv_curator.utils.tracing`):

```
lecture_assistant_turn [AGENT]       question in, answer out
├─ memory_claim [GUARDRAIL]          session ID only, never the caller
├─ memory_load [MEMORY]
├─ agent_loop [CHAIN]
│  ├─ call_llm [CHAT_MODEL]          messages, reply, tool calls, token usage
│  ├─ <tool> [TOOL]                  arguments and result; ERROR status on an error result
│  │  ├─ embed_query [EMBEDDING]     search_course_content only
│  │  └─ pgvector_search [RETRIEVER] chunks with scores
│  └─ call_llm [CHAT_MODEL] ...
└─ memory_save [MEMORY]
```

Each trace carries the session ID as `mlflow.trace.session`, a client request ID (`req-<uuid>`), and
the tags `git_sha` (`-dirty` for uncommitted changes) and `model_version`, overridable through `GIT_SHA`
and `MODEL_VERSION`. `scripts/agent_trace_check.py` traces two turns of one session and finds both with one
filter; [traces/request_trace.json](traces/request_trace.json) outlines a dev request without its content.

## What a trace holds

A trace holds the lecturer's question, the agent's answer, and every tool result: course text, Genie rows and
transcript turns. Transcripts and chats can name students. Traces are therefore as sensitive as the
lecture tables, and an example shared outside the workspace is sanitized first.

## Who can read and write traces

| Who | dev | acc, prd | Why |
|---|---|---|---|
| The developer | Read and write | Read | Runs and debugs the agent in dev; inspects deployed behaviour |
| `sp-deploy-pablo-<env>`, the runtime service principal | SELECT, MODIFY on tables; SELECT on views | The same | The deployed agent writes its own traces |
| `sp-monitoring-llmops` | SELECT | SELECT | The course's monitoring reads traces across students |
| Other students, `grp-students-llmops` | None | None | Traces can hold course text that names students |

The service principal is the one named in the UC secret `databricks_client_id` of each schema. The script
grants it directly on every trace table and view, so the access holds even if its schema-wide grant is
narrowed. The developer can grant only in dev; `--verify-only` checks acc and prd without changing
anything.

## Known limitations

- `account users` holds MANAGE on every course catalog, so any workspace user could change who reads the
  trace tables. The course set this; the project cannot narrow it.
- The service principal also holds ALL PRIVILEGES on its schema, wider than tracing needs.
