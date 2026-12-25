from __future__ import annotations

import importlib.metadata
import os
from contextlib import closing
from pathlib import Path
from typing import Any, NoReturn

from benchbox.core.exceptions import ConfigurationError, ReadOnlyPlatformError
from benchbox.core.hooks.platform_hooks import parse_bool
from benchbox.platforms.base import DriverIsolationCapability, PlatformAdapter
from benchbox.platforms.base.config_utils import build_adapter_config, make_platform_config_builder
from benchbox.platforms.base.remote_work import StartedRemoteWork, cancel_cursor_query
from benchbox.platforms.base.sql_execution import execute_sql_query
from benchbox.utils.dialect_utils import render_e6data_sql

E6DATA_DEFAULT_PORT = 443
E6DATA_SQL_DIALECT = "databricks"
E6DATA_DRIVER_PACKAGE = "e6data-python-connector"
_REQUIRED_FIELDS = ("host", "username", "password", "catalog", "schema")
_CONNECTION_FIELDS = (*_REQUIRED_FIELDS, "port", "cluster_name", "secure", "ssl_cert")
_RUN_FIELDS = (
    "driver_package",
    "driver_version",
    "driver_version_requested",
    "driver_version_resolved",
    "driver_version_actual",
    "driver_runtime_strategy",
    "driver_runtime_path",
    "driver_runtime_python_executable",
    "driver_auto_install",
    "driver_auto_install_used",
    "dry_run",
    "verbose_enabled",
    "very_verbose",
)


class E6dataCursor:
    def __init__(self, cursor: Any, started_work: StartedRemoteWork) -> None:
        self._cursor = cursor
        self._started_work = started_work
        self._work_key = f"cursor-{id(self)}"

    @property
    def query_id(self) -> str | None:
        return self._cursor.query_id

    @property
    def description(self) -> Any:
        return self._cursor.description

    def execute(self, operation: str) -> None:
        self._started_work.add(self._work_key, self)
        self._cursor.execute(operation)

    def fetchone(self) -> Any:
        rows = self._cursor.fetchone()
        return rows[0] if rows else None

    def fetchmany(self, size: int) -> list[Any]:
        return self._cursor.fetchmany(size) or []

    def fetchall(self) -> list[Any]:
        return self._cursor.fetchall() or []

    def cancel(self) -> None:
        self._cursor.cancel(self.query_id)

    def close(self) -> None:
        self._started_work.discard(self._work_key)
        self._cursor.close()


class E6dataConnection:
    def __init__(self, connection: Any, catalog: str, schema: str, started_work: StartedRemoteWork) -> None:
        self._connection = connection
        self._catalog = catalog
        self._schema = schema
        self._started_work = started_work

    def cursor(self) -> E6dataCursor:
        cursor = self._connection.cursor(catalog_name=self._catalog, db_name=self._schema)
        return E6dataCursor(cursor, self._started_work)

    def table_names(self) -> list[str]:
        return [str(name).lower() for name in self._connection.get_tables(self._catalog, self._schema)]

    def commit(self) -> None:
        return None

    def rollback(self) -> None:
        return None

    def close(self) -> None:
        self._connection.close()


class E6dataAdapter(PlatformAdapter):
    driver_isolation_capability = DriverIsolationCapability.FEASIBLE_CLIENT_ONLY
    plan_capture_phase_eligible = False
    _supported_tuning_type_names = ()

    def __init__(self, **config: Any) -> None:
        super().__init__(**config)
        self.host = config.get("host")
        self.port = int(config.get("port") or E6DATA_DEFAULT_PORT)
        self.username = config.get("username")
        self.password = config.get("password")
        self.catalog = config.get("catalog")
        self.schema = config.get("schema")
        self.cluster_name = config.get("cluster_name")
        secure = config.get("secure")
        self.secure = parse_bool(secure) if isinstance(secure, str) else secure is not False
        self.ssl_cert = config.get("ssl_cert")
        self.skip_database_management = True
        self._started_work = StartedRemoteWork()

    @property
    def platform_name(self) -> str:
        return "e6data"

    def get_target_dialect(self) -> str:
        return E6DATA_SQL_DIALECT

    @staticmethod
    def add_cli_arguments(parser: Any) -> None:
        if not hasattr(parser, "add_argument_group"):
            return
        group = parser.add_argument_group("e6data Arguments")
        group.add_argument("--e6data-host", dest="host", help="e6data cluster hostname")
        group.add_argument("--e6data-port", dest="port", type=int, help="e6data cluster port (default 443)")
        group.add_argument("--e6data-username", dest="username", help="e6data account email")
        group.add_argument("--e6data-catalog", dest="catalog", help="Catalog that holds the benchmark tables")
        group.add_argument("--e6data-schema", dest="schema", help="Schema that holds the benchmark tables")

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> E6dataAdapter:
        settings = build_adapter_config(
            config, platform="e6data", generated_key=None, fields=_CONNECTION_FIELDS, include_none=False
        )
        for field in _REQUIRED_FIELDS:
            if settings.get(field) is None and (value := os.environ.get(f"E6DATA_{field.upper()}")):
                settings[field] = value
        settings["force_recreate"] = config.get("force", config.get("force_recreate", False))
        return cls(**settings, **{key: config[key] for key in _RUN_FIELDS if key in config})

    @staticmethod
    def _client_version() -> str | None:
        try:
            return importlib.metadata.version(E6DATA_DRIVER_PACKAGE)
        except importlib.metadata.PackageNotFoundError:
            return None

    def get_platform_info(self, connection: Any = None) -> dict[str, Any]:
        info = super().get_platform_info(connection)
        info.update(
            connection_mode="remote",
            client_library_version=self._client_version(),
            host=self.host,
            port=self.port,
            configuration={
                "catalog": self.catalog,
                "schema": self.schema,
                "cluster_name": self.cluster_name,
                "secure": self.secure,
            },
        )
        return info

    def _connect(self) -> E6dataConnection:
        missing = [field for field in _REQUIRED_FIELDS if not getattr(self, field)]
        if missing:
            options = " ".join(f"--platform-option {field}=<value>" for field in missing)
            raise ConfigurationError(
                f"e6data needs {', '.join(missing)}. Pass {options}, or set "
                f"{', '.join(f'E6DATA_{field.upper()}' for field in missing)}"
            )
        try:
            from e6data_python_connector import Connection
        except ImportError as exc:
            raise ImportError("Install the e6data connector with uv add 'benchbox[e6data]'") from exc
        connection = Connection(
            host=self.host,
            port=self.port,
            username=self.username,
            password=self.password,
            catalog=self.catalog,
            database=self.schema,
            cluster_name=self.cluster_name,
            secure=self.secure,
            ssl_cert=self.ssl_cert,
        )
        return E6dataConnection(connection, self.catalog, self.schema, self._started_work)

    def create_connection(self, **connection_config: Any) -> E6dataConnection:
        if self.force_recreate:
            raise RuntimeError(
                "e6data does not support --force-recreate: BenchBox only queries tables that already exist"
            )
        self.handle_existing_database(**connection_config)
        return self._connect()

    def new_stream_connection(self, connection: Any, *, benchmark_type: str | None = None) -> E6dataConnection:
        del connection, benchmark_type
        return self._connect()

    def check_benchmark_tables_exist(self, **connection_config: Any) -> bool:
        benchmark = getattr(self, "benchmark", None) or getattr(self, "benchmark_instance", None)
        expected = {name.lower() for name in self._get_expected_tables(benchmark) or []}
        with closing(self._connect()) as connection:
            missing = sorted(expected.difference(connection.table_names()))
        if missing:
            raise ConfigurationError(
                f"{self.catalog}.{self.schema} has no {', '.join(missing)}. BenchBox only queries e6data, so the "
                "benchmark tables must already exist in the catalog and schema you select"
            )
        return True

    def _get_existing_tables(self, connection: E6dataConnection) -> list[str]:
        return connection.table_names()

    def get_table_row_count(self, connection: E6dataConnection, table: str) -> int:
        with closing(connection.cursor()) as cursor:
            cursor.execute(render_e6data_sql(f"SELECT COUNT(*) FROM {table}"))
            return int(cursor.fetchone()[0])

    def _refuse_write(self, action: str) -> NoReturn:
        raise ReadOnlyPlatformError(
            f"BenchBox cannot {action} on e6data: the platform is query-only and uses tables that already exist"
        )

    def create_schema(self, benchmark: Any, connection: Any) -> float:
        self._refuse_write("create tables")

    def load_data(
        self, benchmark: Any, connection: Any, data_dir: Path
    ) -> tuple[dict[str, int], float, dict[str, Any] | None]:
        self._refuse_write("load data")

    def apply_platform_optimizations(self, platform_config: Any, connection: Any) -> None:
        return None

    def apply_constraint_configuration(self, primary_key_config: Any, foreign_key_config: Any, connection: Any) -> None:
        return None

    def configure_for_benchmark(self, connection: Any, benchmark_type: str) -> None:
        return None

    def execute_query(
        self,
        connection: Any,
        query: str,
        query_id: str,
        benchmark_type: str | None = None,
        scale_factor: float | None = None,
        validate_row_count: bool = True,
        stream_id: int | None = None,
    ) -> dict[str, Any]:
        return execute_sql_query(
            connection,
            render_e6data_sql(query),
            query_id,
            log_verbose=self.log_verbose,
            build_query_result_with_validation=self._build_query_result_with_validation,
            benchmark_type=benchmark_type,
            scale_factor=scale_factor,
            validate_row_count=validate_row_count,
            stream_id=stream_id,
            timing_fields_for=self.timing_fields_for,
        )

    def cancel_remote_work(self) -> None:
        self._started_work.cancel_all("e6data", cancel_cursor_query)

    def close_connection(self, connection: Any) -> None:
        if connection is not None:
            connection.close()

    def test_connection(self) -> bool:
        try:
            with closing(self._connect()) as connection:
                connection.table_names()
        except Exception as exc:
            self.logger.debug(f"e6data connection test failed: {exc}")
            return False
        return True


_build_e6data_config = make_platform_config_builder(
    "e6data",
    __name__,
    "e6data",
    E6DATA_DRIVER_PACKAGE,
    _CONNECTION_FIELDS,
    consume_explicit_options=True,
)
