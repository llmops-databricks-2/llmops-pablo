"""Export one trace with people's names, GitHub logins and emails replaced, so it can be shared.

The names come from the course tables (`arxiv_curator.utils.trace_sanitize`): every chat sender, transcript
speaker and GitHub actor. After sanitizing, the script checks that no full name or login remains, and
writes nothing if one does. Read the output before sharing it all the same: a name the tables do not hold,
such as one only on a slide, is not caught. Run it from a laptop with a CLI profile for the workspace.

Usage:
    DATABRICKS_CONFIG_PROFILE=<profile> python scripts/sanitize_trace.py --env dev --trace-id <id> --out <file>
"""

import argparse
import json
from pathlib import Path

import mlflow
from databricks.sdk import WorkspaceClient
from loguru import logger

from arxiv_curator.config import load_config
from arxiv_curator.utils.trace_sanitize import Sanitizer, people
from arxiv_curator.utils.tracing import use_experiment


def main(env: str, config_path: str, trace_id: str, out: Path) -> None:
    """Sanitize and write one trace.

    Args:
        env: The target environment (dev, acc or prd).
        config_path: Path to `project_config.yml`.
        trace_id: The trace to export.
        out: Where to write the sanitized trace as JSON.

    Raises:
        RuntimeError: If a full name or login is still present after sanitizing.

    """
    cfg = load_config(config_path, env)
    use_experiment(cfg)
    names, logins = people(WorkspaceClient(), cfg)
    logger.info(f"Removing {len(names)} names and {len(logins)} GitHub logins, and every email address")

    sanitizer = Sanitizer(names, logins)
    clean = sanitizer.value(mlflow.get_trace(trace_id).to_dict())
    leaks = sanitizer.leaks(clean, names, logins)
    if leaks:
        raise RuntimeError(f"{len(leaks)} names or logins remain after sanitizing; nothing was written")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(clean, indent=2, default=str) + "\n")
    logger.info(f"Replaced {sanitizer.replaced} occurrences; wrote {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env", default="dev", choices=["dev", "acc", "prd"])
    parser.add_argument("--config", default="project_config.yml", help="Path to project_config.yml.")
    parser.add_argument("--trace-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.env, args.config, args.trace_id, args.out)
