"""Trace the agent with MLflow: the experiment to log to, a request's identifiers and a trace's outline.

Adapted from the course's notebooks 4.1 and 4.2. Every agent request becomes one trace in the environment's
experiment, whose traces live in Unity Catalog (`arxiv_curator.utils.trace_setup`). Each trace carries:

- `mlflow.trace.session`: the agent's session ID, so one filter finds every turn of a conversation;
- a client request ID, `req-<uuid>` unless the caller passes one;
- the tags `git_sha` and `model_version`, so a trace names the code that produced it.

`git_sha` comes from the `GIT_SHA` environment variable, or from the local checkout with `-dirty` appended
when tracked files have changed. `model_version` comes from `MODEL_VERSION`, or the package version.
"""

import importlib.metadata
import os
import subprocess
from functools import cache
from pathlib import Path
from typing import Any
from uuid import uuid4

import mlflow
from mlflow.entities import Trace

from arxiv_curator.config import ProjectConfig
from arxiv_curator.utils.trace_setup import ensure_trace_location

PACKAGE = "arxiv-curator"
UNKNOWN = "unknown"


def use_experiment(cfg: ProjectConfig) -> str:
    """Send this process's traces to the environment's experiment, after checking its UC trace location.

    Args:
        cfg: The project configuration for the target environment.

    Returns:
        The experiment ID.

    Raises:
        ValueError: If the experiment does not exist or stores its traces elsewhere; run
            `scripts/trace_setup.py` first.

    """
    mlflow.set_tracking_uri("databricks")
    experiment_id = ensure_trace_location(cfg, create=False)
    mlflow.set_experiment(experiment_id=experiment_id)
    return experiment_id


def new_request_id() -> str:
    """Return a new client request ID.

    Returns:
        `req-` followed by a random hex UUID.

    """
    return f"req-{uuid4().hex}"


@cache
def _git_sha() -> str:
    """Return the checkout's short commit SHA, with `-dirty` when tracked files have changed.

    Returns:
        The SHA, or `unknown` outside a git checkout, such as in an installed wheel.

    """
    root = Path(__file__).resolve().parent
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return UNKNOWN
    return f"{sha}-dirty" if dirty else sha


def version_tags() -> dict[str, str]:
    """Return the tags that name the code behind a trace.

    Returns:
        `git_sha` and `model_version`, from the environment when set, otherwise from the checkout and the
        installed package.

    """
    try:
        package_version = importlib.metadata.version(PACKAGE)
    except importlib.metadata.PackageNotFoundError:
        package_version = UNKNOWN
    return {
        "git_sha": os.getenv("GIT_SHA") or _git_sha(),
        "model_version": os.getenv("MODEL_VERSION") or package_version,
    }


def session_filter(session_id: str) -> str:
    """Return the `mlflow.search_traces` filter that finds every trace of a session.

    Args:
        session_id: The agent's session ID.

    Returns:
        The filter string.

    """
    return f"request_metadata.`mlflow.trace.session` = '{session_id}'"


def trace_outline(trace: Trace) -> dict[str, Any]:
    """Describe a trace by its identifiers, tags and span tree, leaving out every input and output.

    The outline is safe to share: it holds no question, answer or tool result, which could quote course
    content that names students.

    Args:
        trace: The trace.

    Returns:
        The trace ID, state, duration, client request ID, session, version tags, and each span's name, type,
        parent, status and duration in milliseconds, in start order.

    """
    info = trace.info
    spans = sorted(trace.data.spans, key=lambda span: span.start_time_ns)
    names = {span.span_id: span.name for span in spans}
    return {
        "trace_id": info.trace_id,
        "state": str(info.state.value if hasattr(info.state, "value") else info.state),
        "duration_ms": info.execution_duration,
        "client_request_id": info.client_request_id,
        "session": info.trace_metadata.get("mlflow.trace.session"),
        "tags": {key: info.tags.get(key) for key in ("git_sha", "model_version")},
        "spans": [
            {
                "name": span.name,
                "type": span.span_type,
                "parent": names.get(span.parent_id),
                "status": span.status.status_code.value
                if hasattr(span.status.status_code, "value")
                else str(span.status.status_code),
                "duration_ms": round((span.end_time_ns - span.start_time_ns) / 1e6),
            }
            for span in spans
        ],
    }
