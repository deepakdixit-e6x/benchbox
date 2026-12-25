from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from click.testing import CliRunner

from benchbox import TPCH
from benchbox.cli.main import cli
from benchbox.core.exceptions import ConfigurationError, ReadOnlyPlatformError
from benchbox.core.platform_manifest import is_query_only_platform
from benchbox.core.platform_registry import PlatformRegistry
from benchbox.core.run_service import RunRefusedError, refuse_unsupported_run
from benchbox.core.runner.runner import LifecyclePhases, run_benchmark_lifecycle
from benchbox.core.schemas import BenchmarkConfig, DatabaseConfig
from benchbox.platforms.e6data import E6dataAdapter
from benchbox.utils.dialect_utils import render_e6data_sql

pytestmark = [pytest.mark.unit, pytest.mark.medium]

TPCH_TABLES = ["CUSTOMER", "LINEITEM", "NATION", "ORDERS", "PART", "PARTSUPP", "REGION", "SUPPLIER"]
CONNECTION = {
    "host": "cluster.example",
    "username": "user@example.com",
    "password": "test-only-token",
    "catalog": "lake",
    "schema": "tpch_sf1",
}


class FakeCursor:
    def __init__(self, service: FakeService) -> None:
        self.service = service
        self.query_id = None
        self.description = [("value", 4)]
        self.rows: list[list[Any]] = []

    def execute(self, operation: str) -> str:
        self.query_id = f"q{len(self.service.statements)}"
        self.service.statements.append(operation)
        if self.service.error:
            raise self.service.error
        self.rows = [[7]]
        return self.query_id

    def fetchone(self) -> list[list[Any]] | None:
        return [self.rows.pop(0)] if self.rows else None

    def fetchall(self) -> list[list[Any]]:
        rows, self.rows = self.rows, []
        return rows

    def cancel(self, query_id: str) -> None:
        self.service.cancelled.append(query_id)

    def close(self) -> None:
        self.service.closed_cursors += 1


class FakeService:
    def __init__(self) -> None:
        self.tables = list(TPCH_TABLES)
        self.statements: list[str] = []
        self.cancelled: list[str] = []
        self.connections: list[dict[str, Any]] = []
        self.cursor_targets: set[tuple[str, str]] = set()
        self.closed_cursors = 0
        self.error: Exception | None = None

    def Connection(self, **kwargs: Any) -> Any:
        self.connections.append(kwargs)
        return SimpleNamespace(cursor=self.cursor, get_tables=lambda catalog, database: self.tables, close=lambda: None)

    def cursor(self, catalog_name: str, db_name: str) -> FakeCursor:
        self.cursor_targets.add((catalog_name, db_name))
        return FakeCursor(self)


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> FakeService:
    fake = FakeService()
    monkeypatch.setitem(sys.modules, "e6data_python_connector", SimpleNamespace(Connection=fake.Connection))
    return fake


def test_rendering_quotes_identifiers_for_e6data() -> None:
    sql = render_e6data_sql(r"SELECT `a b`, 'it\'s' AS note, CAST(x AS STRING) FROM t ORDER BY a, b DESC, c NULLS LAST")

    assert sql == (
        """SELECT "a b", 'it''s' AS "note", CAST("x" AS VARCHAR) FROM "t" """
        """ORDER BY "a" NULLS FIRST, "b" DESC NULLS LAST, "c\""""
    )


def test_every_tpch_query_renders_without_backticks(tmp_path: Path) -> None:
    queries = TPCH(scale_factor=1, output_dir=tmp_path).get_queries(dialect="databricks", base_dialect="netezza")

    assert len(queries) == 22
    assert not [query_id for query_id, query in queries.items() if "`" in render_e6data_sql(query)]


def test_platform_is_registered_as_query_only() -> None:
    assert PlatformRegistry.get_adapter_class("e6data") is E6dataAdapter
    assert is_query_only_platform("e6data")
    assert not is_query_only_platform("duckdb")
    assert not is_query_only_platform(None)


@pytest.mark.parametrize("phases", ["load", "generate,load,power", ["power", "maintenance"], "qualify,power"])
def test_write_phases_are_refused(phases: Any) -> None:
    with pytest.raises(RunRefusedError, match="query-only"):
        refuse_unsupported_run("tpch", platform="e6data", phases=phases)


@pytest.mark.parametrize("phases", [None, "power", ["power", "throughput"]])
def test_query_phases_are_allowed(phases: Any) -> None:
    refuse_unsupported_run("tpch", platform="e6data", phases=phases)


def test_cli_refuses_the_load_phase() -> None:
    result = CliRunner().invoke(
        cli, ["run", "--platform", "e6data", "--benchmark", "tpch", "--phases", "load", "--non-interactive"]
    )

    assert result.exit_code != 0
    assert "query-only" in result.output


def test_connection_uses_the_selected_catalog_and_schema(service: FakeService) -> None:
    connection = E6dataAdapter(**CONNECTION, cluster_name="perf").create_connection()
    connection.cursor()

    assert service.connections[-1] == {
        "host": "cluster.example",
        "port": 443,
        "username": "user@example.com",
        "password": "test-only-token",
        "catalog": "lake",
        "database": "tpch_sf1",
        "cluster_name": "perf",
        "secure": True,
        "ssl_cert": None,
    }
    assert service.cursor_targets == {("lake", "tpch_sf1")}


def test_from_config_reads_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("E6DATA_HOST", "env.example")
    monkeypatch.setenv("E6DATA_PASSWORD", "env-token")

    adapter = E6dataAdapter.from_config({"catalog": "lake", "password": "explicit", "secure": "false", "port": 80})

    assert (adapter.host, adapter.password, adapter.catalog) == ("env.example", "explicit", "lake")
    assert (adapter.secure, adapter.port) == (False, 80)


def test_missing_settings_are_named(service: FakeService) -> None:
    with pytest.raises(ConfigurationError, match="catalog, schema.*E6DATA_CATALOG"):
        E6dataAdapter(**{**CONNECTION, "catalog": None, "schema": None}).create_connection()

    assert not service.connections


def test_missing_tables_stop_the_run(service: FakeService, tmp_path: Path) -> None:
    service.tables.remove("ORDERS")
    adapter = E6dataAdapter(**CONNECTION)
    adapter.benchmark = TPCH(scale_factor=1, output_dir=tmp_path)

    with pytest.raises(ConfigurationError, match="lake.tpch_sf1 has no orders"):
        adapter.create_connection()


def test_writes_are_refused(service: FakeService, tmp_path: Path) -> None:
    adapter = E6dataAdapter(**CONNECTION)

    with pytest.raises(ReadOnlyPlatformError):
        adapter.create_schema(None, None)
    with pytest.raises(ReadOnlyPlatformError):
        adapter.load_data(None, None, tmp_path)
    with pytest.raises(RuntimeError, match="does not support --force-recreate"):
        E6dataAdapter(**CONNECTION, force_recreate=True).create_connection()
    assert not service.statements


def test_row_count_unwraps_the_connector_row(service: FakeService) -> None:
    adapter = E6dataAdapter(**CONNECTION)

    assert adapter.get_table_row_count(adapter.create_connection(), "orders") == 7


def test_row_count_failure_keeps_the_server_error(service: FakeService) -> None:
    adapter = E6dataAdapter(**CONNECTION)
    connection = adapter.create_connection()
    service.error = RuntimeError("no permission on orders")

    with pytest.raises(RuntimeError, match="no permission on orders"):
        adapter.get_table_row_count(connection, "orders")


def test_each_stream_opens_its_own_connection(service: FakeService) -> None:
    adapter = E6dataAdapter(**CONNECTION)
    first = adapter.create_connection()
    opened = len(service.connections)

    assert adapter.new_stream_connection(first) is not first
    assert len(service.connections) == opened + 1


def test_platform_info_records_the_target_without_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("importlib.metadata.version", lambda name: "3.0.3")

    info = E6dataAdapter(**CONNECTION).get_platform_info()

    assert info["client_library_version"] == "3.0.3"
    assert info["configuration"]["catalog"] == "lake"
    assert "test-only-token" not in str(info)
    assert "user@example.com" not in str(info)


def test_failed_query_is_reported_and_its_cursor_closed(service: FakeService) -> None:
    adapter = E6dataAdapter(**CONNECTION)
    connection = adapter.create_connection()
    service.error = RuntimeError("planner rejected the query")

    result = adapter.execute_query(connection, "SELECT 1", "1")

    assert result["status"] == "FAILED"
    assert "planner rejected the query" in result["error"]
    assert service.closed_cursors == 1


def test_cancel_stops_only_running_queries(service: FakeService) -> None:
    adapter = E6dataAdapter(**CONNECTION)
    connection = adapter.create_connection()
    finished, running = connection.cursor(), connection.cursor()
    finished.execute("SELECT 1")
    finished.close()
    running.execute("SELECT 2")

    adapter.cancel_remote_work()

    assert service.cancelled == ["q1"]


def test_power_run_only_queries_existing_tables(
    service: FakeService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BENCHBOX_RESULTS_DIR", str(tmp_path / "results"))
    benchmark = TPCH(scale_factor=1, output_dir=tmp_path / "data")
    monkeypatch.setattr(
        type(benchmark), "generate_data", lambda self, *args, **kwargs: pytest.fail("generated local data")
    )
    database = DatabaseConfig(type="e6data", name="e6data", options=dict(CONNECTION))

    result = run_benchmark_lifecycle(
        BenchmarkConfig(
            name="tpch",
            display_name="TPC-H",
            scale_factor=1,
            test_execution_type="power",
            queries=["1", "6"],
            options={"power_iterations": 1, "power_warmup_iterations": 0},
        ),
        database,
        None,
        platform_config=dict(CONNECTION),
        platform_adapter=E6dataAdapter(**CONNECTION),
        phases=LifecyclePhases(generate=False, load=False, execute=True),
        output_root=str(tmp_path / "data"),
        benchmark_instance=benchmark,
        enable_resource_monitoring=False,
    )

    assert result.query_results
    assert any('"l_returnflag"' in statement for statement in service.statements)
    assert all(statement.lstrip().upper().startswith(("SELECT", "WITH")) for statement in service.statements)
