"""Store the agent's MLflow traces in Unity Catalog and give the runtime service principal access to them.

Adapted from the course's notebook 4.0. Each environment's experiment (`experiment_path` in
`project_config.yml`) is bound to a UC trace location in its own catalog and schema, with the table prefix
`llmops`. MLflow then writes spans to the `llmops_otel_*` tables and reads them through the `llmops_trace_*`
views. The runtime service principal, whose client ID sits in the UC secret `databricks_client_id` of the same
schema, gets SELECT and MODIFY on the tables and SELECT on the views. Notebook 4.0 only grants on
`llmops_otel_*`, so it misses the views; this module grants on both.

The secret is read through the UC secrets REST API, so this runs from a laptop as well as in a job.
"""

import os

import mlflow
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.catalog import PermissionsChange, Privilege, TableType
from loguru import logger
from mlflow.entities.trace_location import UnityCatalog

from arxiv_curator.config import ProjectConfig

TABLE_PREFIX = "llmops"
CLIENT_ID_SECRET = "databricks_client_id"
TABLE_PRIVILEGES = (Privilege.SELECT, Privilege.MODIFY)
VIEW_PRIVILEGES = (Privilege.SELECT,)


def trace_location(cfg: ProjectConfig) -> UnityCatalog:
    """Return the UC trace location for an environment.

    Args:
        cfg: The project configuration for the target environment.

    Returns:
        The location in the environment's catalog and schema, with prefix `llmops`.

    """
    return UnityCatalog(cfg.catalog, cfg.db_schema, TABLE_PREFIX)


def same_location(location: object, expected: UnityCatalog) -> bool:
    """Tell whether an experiment's trace location is the expected UC location.

    Args:
        location: The experiment's `trace_location`; None or another type for an experiment without one.
        expected: The location the environment should use.

    Returns:
        True if both name the same catalog, schema and table prefix.

    """
    return isinstance(location, UnityCatalog) and (
        location.catalog_name,
        location.schema_name,
        location.table_prefix,
    ) == (expected.catalog_name, expected.schema_name, expected.table_prefix)


def ensure_trace_location(cfg: ProjectConfig, create: bool = True) -> str:
    """Bind the environment's experiment to its UC trace location, or check an existing binding.

    Args:
        cfg: The project configuration for the target environment.
        create: Whether to create the experiment when it does not exist.

    Returns:
        The experiment ID.

    Raises:
        ValueError: If the experiment exists with a different trace location, or does not exist and
            `create` is False. Existing traces are never moved.

    """
    os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = cfg.warehouse_id
    expected = trace_location(cfg)
    existing = mlflow.get_experiment_by_name(cfg.experiment_path)
    if existing is None:
        if not create:
            raise ValueError(f"Experiment {cfg.experiment_path} does not exist")
        experiment = mlflow.set_experiment(experiment_name=cfg.experiment_path, trace_location=expected)
        logger.info(f"Created {cfg.experiment_path} with traces in {cfg.full_schema_name}.{TABLE_PREFIX}_*")
        return experiment.experiment_id
    if not same_location(existing.trace_location, expected):
        raise ValueError(
            f"Experiment {cfg.experiment_path} stores traces in {existing.trace_location}, not in "
            f"{cfg.full_schema_name} with prefix {TABLE_PREFIX}. Point experiment_path in project_config.yml "
            "at a new experiment; existing traces are not migrated."
        )
    logger.info(f"{cfg.experiment_path} (id {existing.experiment_id}) stores traces in {expected}")
    return existing.experiment_id


def service_principal_id(w: WorkspaceClient, cfg: ProjectConfig) -> str:
    """Read the runtime service principal's client ID from the schema's UC secret.

    Args:
        w: An authenticated workspace client.
        cfg: The project configuration for the target environment.

    Returns:
        The service principal's application ID, which UC grants use as its principal name.

    """
    name = f"{cfg.full_schema_name}.{CLIENT_ID_SECRET}"
    secret = w.api_client.do("GET", f"/api/2.1/unity-catalog/secrets/{name}", query={"include_value": "true"})
    return secret["effective_value"]


def trace_objects(w: WorkspaceClient, cfg: ProjectConfig) -> dict[str, tuple[Privilege, ...]]:
    """List the schema's trace tables and views with the privileges the service principal needs on each.

    Args:
        w: An authenticated workspace client.
        cfg: The project configuration for the target environment.

    Returns:
        Each trace object's full name, mapped to SELECT for a view and SELECT, MODIFY for a table.

    """
    prefixes = (f"{TABLE_PREFIX}_otel_", f"{TABLE_PREFIX}_trace_")
    return {
        table.full_name: VIEW_PRIVILEGES if table.table_type == TableType.VIEW else TABLE_PRIVILEGES
        for table in w.tables.list(cfg.catalog, cfg.db_schema)
        if table.name.startswith(prefixes)
    }


def effective_privileges(w: WorkspaceClient, securable_type: str, full_name: str, principal: str) -> set[Privilege]:
    """Return the privileges a principal holds on a securable, granted directly, inherited or through a group.

    Filtered by principal, the effective grants API returns the principal's own assignments and those of the
    groups it belongs to, such as `account users`; all of them count.

    Args:
        w: An authenticated workspace client.
        securable_type: `catalog`, `schema` or `table`.
        full_name: The securable's full name.
        principal: The principal, such as a service principal's application ID.

    Returns:
        Every privilege the principal holds on the securable.

    """
    result = w.grants.get_effective(securable_type, full_name, principal=principal)
    return {
        privilege.privilege
        for assignment in result.privilege_assignments or []
        for privilege in assignment.privileges or []
    }


def missing_privileges(held: set[Privilege], needed: tuple[Privilege, ...]) -> list[Privilege]:
    """Return the needed privileges a principal lacks; ALL_PRIVILEGES covers every one.

    Args:
        held: The principal's effective privileges.
        needed: The privileges it needs.

    Returns:
        The needed privileges not held, in the order given.

    """
    if Privilege.ALL_PRIVILEGES in held:
        return []
    return [privilege for privilege in needed if privilege not in held]


def check_trace_access(w: WorkspaceClient, cfg: ProjectConfig, principal: str) -> dict[str, list[Privilege]]:
    """Check that a principal can reach and use every trace object.

    Args:
        w: An authenticated workspace client.
        cfg: The project configuration for the target environment.
        principal: The service principal's application ID.

    Returns:
        Each securable the principal lacks a privilege on, mapped to the privileges it lacks; empty when
        nothing is missing.

    """
    needed: dict[tuple[str, str], tuple[Privilege, ...]] = {
        ("catalog", cfg.catalog): (Privilege.USE_CATALOG,),
        ("schema", cfg.full_schema_name): (Privilege.USE_SCHEMA,),
        **{("table", name): privileges for name, privileges in trace_objects(w, cfg).items()},
    }
    gaps = {}
    for (securable_type, name), privileges in needed.items():
        missing = missing_privileges(effective_privileges(w, securable_type, name, principal), privileges)
        if missing:
            gaps[name] = missing
    return gaps


def grant_trace_access(w: WorkspaceClient, cfg: ProjectConfig, principal: str) -> None:
    """Grant a principal its trace privileges.

    USE CATALOG and USE SCHEMA are granted only when not already held, since the developer cannot grant on the
    catalog. The table and view privileges are always granted directly, so they hold even if a broader
    schema grant is later narrowed.

    Args:
        w: An authenticated workspace client, whose identity can grant on the schema.
        cfg: The project configuration for the target environment.
        principal: The service principal's application ID.

    """
    for securable_type, name, privilege in (
        ("catalog", cfg.catalog, Privilege.USE_CATALOG),
        ("schema", cfg.full_schema_name, Privilege.USE_SCHEMA),
    ):
        if missing_privileges(effective_privileges(w, securable_type, name, principal), (privilege,)):
            w.grants.update(securable_type, name, changes=[PermissionsChange(principal=principal, add=[privilege])])
            logger.info(f"Granted {privilege.value} on {name}")
    for name, privileges in trace_objects(w, cfg).items():
        w.grants.update("table", name, changes=[PermissionsChange(principal=principal, add=list(privileges))])
        logger.info(f"Granted {', '.join(p.value for p in privileges)} on {name}")
