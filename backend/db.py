"""PostgreSQL access, runtime schema introspection and result serialisation."""

from __future__ import annotations

import re
from contextlib import contextmanager
from datetime import date, datetime, time, timezone
from decimal import Decimal
from typing import Any, Iterator

import psycopg
from psycopg import sql as pgsql

from config import settings

# Only allow read-only statements. The connection itself is also opened in a
# read-only transaction, so this is defence in depth rather than the only guard.
_READ_ONLY_RE = re.compile(r"^(SELECT|WITH)\b", re.IGNORECASE)


def _strip_leading_comments(query: str) -> str:
    """Remove whitespace and leading SQL comments before the keyword check."""
    while True:
        query = query.lstrip()
        if query.startswith("--"):
            newline = query.find("\n")
            if newline == -1:
                return ""
            query = query[newline + 1 :]
        elif query.startswith("/*"):
            end = query.find("*/")
            if end == -1:
                return ""
            query = query[end + 2 :]
        else:
            return query

_schema_cache: str | None = None


@contextmanager
def get_connection() -> Iterator[psycopg.Connection]:
    conn = psycopg.connect(
        host=settings.db_host,
        port=settings.db_port,
        dbname=settings.db_name,
        user=settings.db_user,
        password=settings.db_password,
        connect_timeout=5,
        options=(
            f"-c statement_timeout={settings.sql_timeout_ms} "
            "-c default_transaction_read_only=on"
        ),
    )
    try:
        conn.read_only = True
        yield conn
    finally:
        conn.close()


def check_health() -> None:
    """Raise if the database cannot be reached."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
            cur.fetchone()


def _introspect_schema() -> str:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT table_name, column_name, data_type, is_nullable
                FROM information_schema.columns
                WHERE table_schema = 'public'
                ORDER BY table_name, ordinal_position
                """
            )
            columns = cur.fetchall()

            cur.execute(
                """
                SELECT tc.table_name, kcu.column_name,
                       ccu.table_name, ccu.column_name
                FROM information_schema.table_constraints tc
                JOIN information_schema.key_column_usage kcu
                  ON kcu.constraint_name = tc.constraint_name
                 AND kcu.table_schema = tc.table_schema
                JOIN information_schema.constraint_column_usage ccu
                  ON ccu.constraint_name = tc.constraint_name
                 AND ccu.table_schema = tc.table_schema
                WHERE tc.constraint_type = 'FOREIGN KEY'
                  AND tc.table_schema = 'public'
                ORDER BY tc.table_name, kcu.column_name
                """
            )
            foreign_keys = cur.fetchall()

            cur.execute(
                """
                SELECT tc.table_name, kcu.column_name
                FROM information_schema.table_constraints tc
                JOIN information_schema.key_column_usage kcu
                  ON kcu.constraint_name = tc.constraint_name
                 AND kcu.table_schema = tc.table_schema
                WHERE tc.constraint_type = 'PRIMARY KEY'
                  AND tc.table_schema = 'public'
                ORDER BY tc.table_name, kcu.ordinal_position
                """
            )
            primary_keys = {(t, c) for t, c in cur.fetchall()}

            # Surface low-cardinality status-like values and date bounds so the
            # model knows exact enum spellings and dataset time windows without
            # spending extra exploratory SQL calls.
            status_values: dict[tuple[str, str], list[Any]] = {}
            date_ranges: dict[tuple[str, str], tuple[Any, Any]] = {}
            for table, column, data_type, _ in columns:
                if "status" in column.lower() or "state" in column.lower():
                    try:
                        cur.execute(
                            pgsql.SQL("SELECT DISTINCT {col} FROM {tbl} WHERE {col} IS NOT NULL LIMIT 20").format(
                                col=pgsql.Identifier(column), tbl=pgsql.Identifier(table)
                            )
                        )
                        status_values[(table, column)] = [row[0] for row in cur.fetchall()]
                    except psycopg.Error:
                        conn.rollback()
                if data_type == "date" or data_type.startswith("timestamp"):
                    try:
                        cur.execute(
                            pgsql.SQL("SELECT MIN({col})::date, MAX({col})::date FROM {tbl}").format(
                                col=pgsql.Identifier(column), tbl=pgsql.Identifier(table)
                            )
                        )
                        min_d, max_d = cur.fetchone() or (None, None)
                        if min_d is not None and max_d is not None:
                            date_ranges[(table, column)] = (min_d, max_d)
                    except psycopg.Error:
                        conn.rollback()

    fk_map: dict[tuple[str, str], tuple[str, str]] = {}
    for table, column, ref_table, ref_column in foreign_keys:
        fk_map[(table, column)] = (ref_table, ref_column)

    lines: list[str] = ["Database schema (PostgreSQL, public schema):"]
    current_table = None
    for table, column, data_type, is_nullable in columns:
        if table != current_table:
            lines.append(f"\nTable {table}:")
            current_table = table
        notes = []
        if (table, column) in primary_keys:
            notes.append("PRIMARY KEY")
        if (table, column) in fk_map:
            ref_table, ref_column = fk_map[(table, column)]
            notes.append(f"FK -> {ref_table}.{ref_column}")
        if is_nullable == "NO":
            notes.append("NOT NULL")
        if (table, column) in status_values:
            values = ", ".join(repr(v) for v in status_values[(table, column)])
            notes.append(f"values: {values}")
        if (table, column) in date_ranges:
            min_d, max_d = date_ranges[(table, column)]
            notes.append(f"range: {min_d} .. {max_d}")
        suffix = f"  [{'; '.join(notes)}]" if notes else ""
        lines.append(f"  {column} {data_type}{suffix}")

    return "\n".join(lines)


def get_schema_text(force_refresh: bool = False) -> str:
    global _schema_cache
    if _schema_cache is None or force_refresh:
        _schema_cache = _introspect_schema()
    return _schema_cache


def serialize_value(value: Any) -> Any:
    """Convert psycopg values into JSON-friendly values."""
    if value is None:
        return None
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.strftime("%Y-%m-%dT%H:%M:%SZ")
        return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(value, date):
        return value.strftime("%Y-%m-%dT00:00:00Z")
    if isinstance(value, time):
        return value.isoformat()
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [serialize_value(item) for item in value]
    if isinstance(value, dict):
        return {str(k): serialize_value(v) for k, v in value.items()}
    return str(value)


def _strip_code_fence(query: str) -> str:
    """Accept SQL wrapped in a markdown code fence from the model."""
    query = query.strip()
    if not query.startswith("```"):
        return query
    lines = query.splitlines()[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    if lines and lines[0].strip().lower() in {"sql", "postgresql"}:
        lines = lines[1:]
    return "\n".join(lines).strip()


def _normalise_reference_dates(query: str) -> str:
    """Use the configured reference date instead of the machine clock."""
    ref = settings.reference_date
    query = re.sub(r"\bCURRENT_DATE\b", f"DATE '{ref}'", query, flags=re.IGNORECASE)
    query = re.sub(r"\bCURRENT_TIMESTAMP\b", f"TIMESTAMP '{ref} 00:00:00'", query, flags=re.IGNORECASE)
    query = re.sub(r"\bNOW\s*\(\s*\)", f"TIMESTAMP '{ref} 00:00:00'", query, flags=re.IGNORECASE)
    return query


def execute_sql(query: str) -> dict[str, Any]:
    """Run a read-only SELECT/CTE and return serialisable columns and rows."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("SQL query is empty")

    query = _normalise_reference_dates(_strip_code_fence(query))
    if query.endswith(";"):
        query = query[:-1].strip()

    if not _READ_ONLY_RE.match(_strip_leading_comments(query)):
        raise ValueError("Only read-only SELECT / WITH queries are allowed")

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query)
            if cur.description is None:
                raise ValueError("The query did not return a result set")
            columns = [desc.name for desc in cur.description]
            raw_rows = cur.fetchmany(settings.max_rows + 1)
            truncated = len(raw_rows) > settings.max_rows
            raw_rows = raw_rows[: settings.max_rows]

    rows = [[serialize_value(value) for value in row] for row in raw_rows]
    return {
        "columns": columns,
        "rows": rows,
        "row_count": len(rows),
        "truncated": truncated,
    }
