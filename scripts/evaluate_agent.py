"""Evaluate the lecture assistant on the reviewed dataset and log the metrics to the environment's experiment.

The week 4 evaluation; the scorers live in `arxiv_curator.utils.evaluation` and the cases in
`eval/lecture_assistant.jsonl`. Each case runs in its own `eval-<uuid>` session, so the run writes session
rows to Lakebase. Cases run one at a time: the search tool shares one Postgres connection. The run is named
after the commit and tagged with `git_sha`, so runs of different versions can be compared. It writes each
case's pass or fail to `--out`, without answers or rationales, which can quote course content. Run
`scripts/trace_setup.py` first, then run it from a laptop with a CLI profile for the workspace.

Usage:
    DATABRICKS_CONFIG_PROFILE=<profile> python scripts/evaluate_agent.py --env dev
"""

import argparse
import json
import math
import os
from pathlib import Path

# The search tool shares one Postgres connection, so predictions must not run in parallel.
os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", "1")

import mlflow  # noqa: E402
from databricks.sdk import WorkspaceClient  # noqa: E402
from loguru import logger  # noqa: E402

from arxiv_curator.config import load_config  # noqa: E402
from arxiv_curator.utils.eval_dataset import DEFAULT_PATH, load_cases  # noqa: E402
from arxiv_curator.utils.evaluation import SCORERS, make_predict_fn  # noqa: E402
from arxiv_curator.utils.lakebase import connect  # noqa: E402
from arxiv_curator.utils.llm import gateway_client  # noqa: E402
from arxiv_curator.utils.mcp_tools import build_agent_registry  # noqa: E402
from arxiv_curator.utils.session_memory import SessionMemory  # noqa: E402
from arxiv_curator.utils.tracing import use_experiment, version_tags  # noqa: E402


def _value(row: dict, name: str) -> bool | None:
    """Read one scorer's value from a result row.

    Args:
        row: A row of the evaluation results table.
        name: The scorer name.

    Returns:
        The value, or None when the scorer did not apply.

    """
    value = row.get(f"{name}/value")
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return value in (True, "yes", "True", "true", 1)


def main(env: str, config_path: str, dataset: Path, out: Path) -> None:
    """Run the evaluation for one environment.

    Args:
        env: The target environment (dev, acc or prd).
        config_path: Path to `project_config.yml`.
        dataset: The reviewed cases.
        out: Where to write each case's results as JSON.

    """
    cfg = load_config(config_path, env)
    use_experiment(cfg)
    cases = load_cases(dataset)
    w = WorkspaceClient()
    memory = SessionMemory(cfg, w)
    tags = version_tags()

    with connect(cfg, w) as conn:
        registry = build_agent_registry(conn, cfg, w)
        predict = make_predict_fn(gateway_client(w), cfg.llm_endpoint, registry, memory, w.current_user.me().user_name)
        with mlflow.start_run(run_name=f"eval-{tags['git_sha']}", tags={**tags, "dataset": dataset.name}):
            results = mlflow.genai.evaluate(
                data=[case.to_mlflow() for case in cases], predict_fn=predict, scorers=SCORERS
            )

    logger.info("== Metrics")
    for name, value in sorted(results.metrics.items()):
        logger.info(f"{name}: {value:.2f}")

    names = [scorer.name for scorer in SCORERS]
    rows = results.tables["eval_results"].to_dict("records")
    by_question = {case.question: case for case in cases}
    summary = []
    for row in rows:
        request = row["request"] if isinstance(row["request"], dict) else json.loads(row["request"])
        case = by_question[request["question"]]
        scores = {name: _value(row, name) for name in names}
        summary.append({"case_id": case.id, "category": case.category, "trace_id": row["trace_id"], **scores})
        marks = ", ".join(f"{n}={'-' if v is None else ('pass' if v else 'FAIL')}" for n, v in scores.items())
        logger.info(f"{case.id}: {marks}")
    # MLflow can fail to log a case's trace, which drops its row from the table but not from the metrics.
    for case in cases:
        if case.id not in {item["case_id"] for item in summary}:
            logger.warning(f"{case.id}: no result row; MLflow did not log its trace")
            summary.append({"case_id": case.id, "category": case.category, "trace_id": None, "not_scored": True})
    summary.sort(key=lambda item: [c.id for c in cases].index(item["case_id"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"tags": tags, "metrics": results.metrics, "cases": summary}, indent=2) + "\n")
    logger.info(f"Wrote the results to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env", default="dev", choices=["dev", "acc", "prd"])
    parser.add_argument("--config", default="project_config.yml", help="Path to project_config.yml.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--out", type=Path, default=Path("eval/results/latest.json"))
    args = parser.parse_args()
    main(args.env, args.config, args.dataset, args.out)
