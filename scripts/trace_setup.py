"""Store an environment's agent traces in Unity Catalog and grant its runtime service principal access.

The script version of the course's notebook 4.0; the work happens in `arxiv_curator.utils.trace_setup`. It
binds the environment's experiment to the UC trace location `<catalog>.<schema>` with prefix `llmops`, or
stops if the experiment stores its traces elsewhere. It then grants the service principal named by the UC
secret `databricks_client_id` SELECT and MODIFY on the trace tables and SELECT on the views. Last, it lists
the trace objects and checks the service principal's effective privileges.

The developer can grant only in dev. In acc and prd, where the developer can only read, run it with
`--verify-only`: it checks the binding and the privileges and changes nothing.

Usage:
    DATABRICKS_CONFIG_PROFILE=<profile> python scripts/trace_setup.py --env dev
    DATABRICKS_CONFIG_PROFILE=<profile> python scripts/trace_setup.py --env acc --verify-only
"""

import argparse

import mlflow
from databricks.sdk import WorkspaceClient
from loguru import logger

from arxiv_curator.config import load_config
from arxiv_curator.utils.trace_setup import (
    check_trace_access,
    ensure_trace_location,
    grant_trace_access,
    service_principal_id,
    trace_objects,
)


def main(env: str, config_path: str, verify_only: bool) -> None:
    """Set up, or only check, trace storage for one environment.

    Args:
        env: The target environment (dev, acc or prd).
        config_path: Path to `project_config.yml`.
        verify_only: Check the binding and privileges without creating or granting anything.

    Raises:
        RuntimeError: If no trace tables exist or the service principal still lacks a privilege.

    """
    cfg = load_config(config_path, env)
    mlflow.set_tracking_uri("databricks")
    w = WorkspaceClient()

    logger.info(f"== 1. Trace location of {cfg.experiment_path}")
    ensure_trace_location(cfg, create=not verify_only)

    logger.info("== 2. Trace tables and views")
    objects = trace_objects(w, cfg)
    for name, privileges in objects.items():
        logger.info(f"{name}: the service principal needs {', '.join(p.value for p in privileges)}")
    if not any(".llmops_otel_" in name for name in objects):
        raise RuntimeError(f"No llmops_otel_* tables in {cfg.full_schema_name}")

    principal = service_principal_id(w, cfg)
    logger.info(f"== 3. Service principal {principal}")
    if not verify_only:
        grant_trace_access(w, cfg, principal)
    gaps = check_trace_access(w, cfg, principal)
    if gaps:
        raise RuntimeError(f"The service principal lacks: {gaps}")
    logger.info("The service principal holds every trace privilege it needs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env", default="dev", choices=["dev", "acc", "prd"])
    parser.add_argument("--config", default="project_config.yml", help="Path to project_config.yml.")
    parser.add_argument("--verify-only", action="store_true", help="Check without creating or granting.")
    args = parser.parse_args()
    main(args.env, args.config, args.verify_only)
