"""Tests for the trace location check and the trace privileges, without a workspace."""

from types import SimpleNamespace

import pytest
from databricks.sdk.service.catalog import Privilege, TableType
from mlflow.entities.trace_location import UnityCatalog

from arxiv_curator.config import ProjectConfig
from arxiv_curator.utils import trace_setup
from arxiv_curator.utils.trace_setup import (
    TABLE_PRIVILEGES,
    VIEW_PRIVILEGES,
    ensure_trace_location,
    missing_privileges,
    same_location,
    trace_location,
    trace_objects,
)

CFG = ProjectConfig(
    catalog="llmops_dev",
    schema="pablo",
    volume="v",
    llm_endpoint="chat",
    embedding_endpoint="embed",
    embedding_service="embed-service",
    experiment_path="/llmops/pablo-dev",
    warehouse_id="wh",
    github_org="org",
    github_secret_scope="scope",
    github_secret_key="key",
    lakebase_project_id="lb",
)


def test_trace_location_uses_the_environments_schema() -> None:
    """The trace location sits in the environment's own catalog and schema, with prefix llmops."""
    location = trace_location(CFG)
    assert (location.catalog_name, location.schema_name, location.table_prefix) == ("llmops_dev", "pablo", "llmops")


@pytest.mark.parametrize(
    ("location", "expected"),
    [
        (UnityCatalog("llmops_dev", "pablo", "llmops"), True),
        (UnityCatalog("llmops_acc", "pablo", "llmops"), False),
        (UnityCatalog("llmops_dev", "pablo", "other"), False),
        (None, False),
    ],
)
def test_same_location(location: object, expected: bool) -> None:
    """Only the same catalog, schema and prefix count as the same location."""
    assert same_location(location, trace_location(CFG)) is expected


def test_an_experiment_elsewhere_stops_the_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    """An existing experiment with another trace location raises instead of being rebound."""
    existing = SimpleNamespace(experiment_id="1", trace_location=UnityCatalog("llmops_acc", "pablo", "llmops"))
    monkeypatch.setattr(trace_setup.mlflow, "get_experiment_by_name", lambda name: existing)
    with pytest.raises(ValueError, match="not migrated"):
        ensure_trace_location(CFG)


def test_a_matching_experiment_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    """An existing experiment with the expected location is returned as it is."""
    existing = SimpleNamespace(experiment_id="42", trace_location=trace_location(CFG))
    monkeypatch.setattr(trace_setup.mlflow, "get_experiment_by_name", lambda name: existing)
    assert ensure_trace_location(CFG) == "42"


def test_verify_only_does_not_create(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing experiment raises when creation is off."""
    monkeypatch.setattr(trace_setup.mlflow, "get_experiment_by_name", lambda name: None)
    with pytest.raises(ValueError, match="does not exist"):
        ensure_trace_location(CFG, create=False)


def test_trace_objects_cover_tables_and_views() -> None:
    """Tables need SELECT and MODIFY, views SELECT; other tables in the schema are left out."""
    tables = [
        SimpleNamespace(name="llmops_otel_spans", full_name="c.s.llmops_otel_spans", table_type=TableType.MANAGED),
        SimpleNamespace(name="llmops_trace_unified", full_name="c.s.llmops_trace_unified", table_type=TableType.VIEW),
        SimpleNamespace(name="lecture_chunks", full_name="c.s.lecture_chunks", table_type=TableType.MANAGED),
    ]
    w = SimpleNamespace(tables=SimpleNamespace(list=lambda catalog, schema: tables))
    assert trace_objects(w, CFG) == {
        "c.s.llmops_otel_spans": TABLE_PRIVILEGES,
        "c.s.llmops_trace_unified": VIEW_PRIVILEGES,
    }


@pytest.mark.parametrize(
    ("held", "missing"),
    [
        ({Privilege.ALL_PRIVILEGES}, []),
        ({Privilege.SELECT, Privilege.MODIFY}, []),
        ({Privilege.SELECT}, [Privilege.MODIFY]),
        (set(), [Privilege.SELECT, Privilege.MODIFY]),
    ],
)
def test_missing_privileges(held: set[Privilege], missing: list[Privilege]) -> None:
    """ALL_PRIVILEGES covers everything; otherwise each needed privilege must be held."""
    assert missing_privileges(held, TABLE_PRIVILEGES) == missing
