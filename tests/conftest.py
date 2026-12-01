"""Shared test setup: traces from the agent's spans go to a throwaway local store, never to the workspace."""

from collections.abc import Iterator
from pathlib import Path

import mlflow
import pytest


@pytest.fixture(autouse=True, scope="session")
def local_trace_store(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """Point MLflow at a SQLite store in a temporary directory for the whole test session.

    Args:
        tmp_path_factory: Pytest's temporary directory factory.

    Yields:
        The directory holding the store.

    """
    directory = tmp_path_factory.mktemp("mlflow")
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{directory / 'mlflow.db'}")
    experiment_id = mlflow.create_experiment("tests", artifact_location=(directory / "artifacts").as_uri())
    mlflow.set_experiment(experiment_id=experiment_id)
    yield directory
    mlflow.set_tracking_uri(previous)
