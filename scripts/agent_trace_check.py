"""Trace two turns of one session in dev, find both with one filter, and save the first trace's outline.

The week 4 check for tracing. It sends the agent's traces to the environment's experiment, whose traces live
in Unity Catalog (run `scripts/trace_setup.py` first). It asks a question and a follow-up in a new session,
then finds both traces with one `mlflow.search_traces` filter on the session ID and checks each carries the
session, a client request ID and the version tags. It logs the first trace's span tree and writes its
outline, which holds no question, answer or tool result, to `--out`. It writes session rows under a
`check-<uuid>` ID. Run it from a laptop with a CLI profile for the workspace.

Usage:
    DATABRICKS_CONFIG_PROFILE=<profile> python scripts/agent_trace_check.py --env dev
"""

import argparse
import json
from pathlib import Path
from uuid import uuid4

import mlflow
from databricks.sdk import WorkspaceClient
from loguru import logger

from arxiv_curator.config import load_config
from arxiv_curator.utils.agent_loop import run_turn
from arxiv_curator.utils.lakebase import connect
from arxiv_curator.utils.llm import gateway_client
from arxiv_curator.utils.mcp_tools import build_agent_registry
from arxiv_curator.utils.session_memory import SessionMemory
from arxiv_curator.utils.tracing import session_filter, trace_outline, use_experiment

QUESTION = "What did the course say about how to split documents into chunks for retrieval?"
FOLLOW_UP = "Which lecture and slide page was that on? Answer in one sentence."


def main(env: str, config_path: str, out: Path) -> None:
    """Trace two turns and check what the traces carry.

    Args:
        env: The target environment (dev, acc or prd).
        config_path: Path to `project_config.yml`.
        out: Where to write the first trace's outline as JSON.

    Raises:
        RuntimeError: If the session filter does not find exactly the two turns, or a trace lacks its session,
            request ID or version tags.

    """
    cfg = load_config(config_path, env)
    experiment_id = use_experiment(cfg)
    w = WorkspaceClient()
    caller = w.current_user.me().user_name
    memory = SessionMemory(cfg, w)
    session_id = f"check-{uuid4()}"

    logger.info(f"== 1. Two turns in session {session_id}")
    with connect(cfg, w) as conn:
        registry = build_agent_registry(conn, cfg, w)
        client = gateway_client(w)
        request_ids = []
        for question in (QUESTION, FOLLOW_UP):
            request_id = f"req-{uuid4().hex}"
            run = run_turn(
                client, cfg.llm_endpoint, registry, memory, session_id, caller, question, request_id=request_id
            )
            request_ids.append(request_id)
            tools = ", ".join(call["name"] for call in run.tool_calls) or "none"
            logger.info(f"{request_id}: tools {tools}; answer: {run.answer[:200]}")

    logger.info(f"== 2. Traces found by session in experiment {experiment_id}")
    mlflow.flush_trace_async_logging()
    traces = mlflow.search_traces(
        locations=[experiment_id],
        filter_string=session_filter(session_id),
        return_type="list",
        order_by=["timestamp ASC"],
    )
    outlines = [trace_outline(trace) for trace in traces]
    for outline in outlines:
        logger.info(f"{outline['trace_id']}: request {outline['client_request_id']}, tags {outline['tags']}")
    if sorted(o["client_request_id"] for o in outlines) != sorted(request_ids):
        raise RuntimeError(f"Expected the two turns' traces, found {[o['client_request_id'] for o in outlines]}")
    if any(o["session"] != session_id or not all(o["tags"].values()) for o in outlines):
        raise RuntimeError("A trace lacks its session or a version tag")

    first = next(o for o in outlines if o["client_request_id"] == request_ids[0])
    logger.info("== 3. Span tree of the first turn")
    for span in first["spans"]:
        logger.info(
            f"  {span['name']} [{span['type']}] under {span['parent']}: {span['duration_ms']} ms, {span['status']}"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(first, indent=2) + "\n")
    logger.info(f"Wrote the outline to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env", default="dev", choices=["dev", "acc", "prd"])
    parser.add_argument("--config", default="project_config.yml", help="Path to project_config.yml.")
    parser.add_argument("--out", type=Path, default=Path("proposal/traces/request_trace.json"))
    args = parser.parse_args()
    main(args.env, args.config, args.out)
