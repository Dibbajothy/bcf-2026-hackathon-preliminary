"""Gemini tool-calling agent that turns a question into a structured answer."""

from __future__ import annotations

import ast
import json
import logging
import math
import operator
import re
import time
from typing import Any

from google import genai
from google.genai import types

import db
import external
from config import settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a precise PostgreSQL analyst. Answer by calling tools. Never invent data.

DATABASE SCHEMA
===============
{schema}

DATES
=====
Today is {reference_date}. Use explicit DATE literals; never CURRENT_DATE/NOW().
Use the [range: MIN .. MAX] notes instead of running exploratory MIN/MAX queries.

HOW TO ANSWER (aim for exactly ONE tool call)
=============================================
- Database-only: run_sql(sql, finalize=true, result_type=...).
- External-only (never touch the database):
  * rates / conversions: get_exchange_rate(base, target, date?, amount?, finalize=true)
  * currency name / count: get_supported_currencies(symbol=... | return_count=true, finalize=true)
  * coordinates: get_location(place, fields=[...], finalize=true)
- Database + currency conversion: run_sql with the money value as the LAST
  column plus convert_base, convert_target, convert_date?, finalize=true,
  result_type.
- Only if finalize failed: fix the query, or use finalize_sql / final_answer.

SQL RULES
=========
- The schema is authoritative; map words to tables/columns by meaning and FKs.
- One read-only SELECT/WITH per call. If truncated=true, aggregate further.
- SELECT exactly the requested columns, in the requested order. Put helper
  values (counts, totals) in ORDER BY, not SELECT, unless requested.
- ORDER BY exactly what the question asks. Do NOT add extra tie-breakers.
- Full precision: no ROUND unless asked.
- Months: DATE_TRUNC('month', col)::date (never TO_CHAR).
- Shape: one value -> scalar; one row with several fields -> record;
  many rows -> table.

BUSINESS GLOSSARY (use the exact status spellings shown in the schema)
=====================================================================
- Paid invoices: status meaning paid. Money received / revenue = SUM(invoice
  total) of paid invoices.
- Outstanding / owed: statuses meaning unpaid or partially paid; amount =
  SUM(invoice total).
- Overdue: outstanding AND due date < today. Days overdue = today - due date.
- Invoiced / billed amount: SUM(invoice total). Exclude void invoices only
  when the question asks.
- Line-item revenue: SUM(line total) on the order-item table.
- Sales rep / order creator: the employee FK on the ORDER table.
- Revenue attributed to an employee, team, or department always flows
  employee -> orders they created -> invoices of those orders
  (never the invoice's own creator column).
- Direct reports: employee manager FK. Department's employees: employee
  department FK.
- Net pay: net-pay column on the payroll-item table.
- Pay deviation ratio: (net pay - basic salary) / basic salary.
- Monetary amounts are in the base currency of any requested conversion.
"""


def _safe_calculate(expression: str) -> float:
    """Evaluate a simple arithmetic expression without using eval()."""
    operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def evaluate(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            return operators[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in operators:
            return operators[type(node.op)](evaluate(node.operand))
        raise ValueError(f"Unsupported expression element: {ast.dump(node)}")

    return evaluate(ast.parse(expression, mode="eval"))


def _infer_result_type(columns: list[str], rows: list[list[Any]]) -> str:
    if len(rows) == 1 and len(columns) <= 1:
        return "scalar"
    if len(rows) == 1:
        return "record"
    return "table"


_NUMERIC_STRING_RE = re.compile(
    r"^-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?$"
)
_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATETIME_NO_TZ_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?$"
)
_DATETIME_MILLIS_Z_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+Z$"
)


def _coerce_scalar(value: Any) -> Any:
    """Turn plain numeric and date strings into the expected JSON shapes.

    The final-answer tool schema uses strings for row values because that is
    the most portable Gemini function-calling schema. This restores numbers
    for the API response while leaving IDs such as "EMP0001" untouched, and
    normalises date strings to the ISO-8601 form used by the test cases.
    """
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, str):
        if _NUMERIC_STRING_RE.match(value):
            try:
                return int(value)
            except ValueError:
                try:
                    return float(value)
                except ValueError:
                    return value
        if value.endswith("+00:00"):
            value = value[:-6] + "Z"
        if _DATETIME_MILLIS_Z_RE.match(value):
            value = value.split(".")[0] + "Z"
        if _DATE_ONLY_RE.match(value):
            return f"{value}T00:00:00Z"
        if _DATETIME_NO_TZ_RE.match(value):
            value = value.replace(" ", "T")
            value = re.sub(r"\.\d+$", "", value)
            return value + "Z"
    return value


def _normalise_rows(rows: Any, columns: list[str]) -> list[list[Any]]:
    if rows is None:
        return []
    if isinstance(rows, dict):
        rows = [rows]
    if not isinstance(rows, list):
        rows = [rows]

    normalised: list[list[Any]] = []
    for row in rows:
        if isinstance(row, dict):
            keys = columns or list(row.keys())
            normalised.append(
                [_coerce_scalar(db.serialize_value(row.get(key))) for key in keys]
            )
        elif isinstance(row, (list, tuple)):
            normalised.append(
                [_coerce_scalar(db.serialize_value(value)) for value in row]
            )
        else:
            normalised.append([_coerce_scalar(db.serialize_value(row))])
    return normalised


def _normalise_final(payload: dict[str, Any], source_default: str = "database") -> dict[str, Any]:
    result_type = str(payload.get("result_type", "")).strip().lower()
    columns = payload.get("columns") or []
    if isinstance(columns, str):
        try:
            parsed_columns = json.loads(columns)
            columns = parsed_columns if isinstance(parsed_columns, list) else [columns]
        except json.JSONDecodeError:
            columns = [columns]
    columns = [str(column) for column in columns]

    raw_rows = payload.get("rows")
    if isinstance(raw_rows, str):
        try:
            parsed_rows = json.loads(raw_rows)
            if isinstance(parsed_rows, list):
                raw_rows = parsed_rows
        except json.JSONDecodeError:
            pass

    rows = _normalise_rows(raw_rows, columns)

    if result_type not in {"scalar", "record", "table"}:
        result_type = _infer_result_type(columns, rows)

    if result_type == "scalar":
        if len(rows) > 1:
            rows = rows[:1]
        if not rows:
            rows = [[None]]
        if len(rows[0]) > 1:
            rows = [[rows[0][0]]]
        if not columns:
            columns = ["value"]
        columns = columns[:1]
    else:
        if not columns:
            width = max((len(row) for row in rows), default=0)
            columns = [f"column_{index + 1}" for index in range(width)]
        elif rows:
            width = max(len(row) for row in rows)
            if len(columns) < width:
                columns.extend(f"column_{index + 1}" for index in range(len(columns), width))

    source = str(payload.get("source", source_default)).strip().lower()
    if source not in {"database", "external", "mixed"}:
        source = source_default

    return {
        "result_type": result_type,
        "columns": columns,
        "rows": rows,
        "meta": {"row_count": len(rows), "source": source},
    }


def _extract_json(text: str) -> dict[str, Any] | None:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _tool_declarations() -> list[types.FunctionDeclaration]:
    """Explicit declarations keep the wire format stable across SDK versions."""
    return [
        types.FunctionDeclaration(
            name="run_sql",
            description=(
                "Execute a read-only PostgreSQL SELECT/CTE query and return "
                "column names, rows, row_count and truncated. Pass finalize=true "
                "and result_type to submit in one step. For mixed DB + currency "
                "conversion questions, also pass convert_base, convert_target, "
                "and optional convert_date to multiply the last numeric column "
                "by the Frankfurter exchange rate and submit as mixed in one step."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "sql": types.Schema(
                        type=types.Type.STRING,
                        description="A single PostgreSQL SELECT or WITH query.",
                    ),
                    "finalize": types.Schema(
                        type=types.Type.BOOLEAN,
                        description="Set true to submit the result immediately.",
                    ),
                    "result_type": types.Schema(
                        type=types.Type.STRING,
                        enum=["scalar", "record", "table"],
                        description="Required when finalize=true.",
                    ),
                    "convert_base": types.Schema(
                        type=types.Type.STRING,
                        description="Optional source currency code (e.g. EUR) for mixed currency conversion.",
                    ),
                    "convert_target": types.Schema(
                        type=types.Type.STRING,
                        description="Optional target currency code (e.g. USD) for mixed currency conversion.",
                    ),
                    "convert_date": types.Schema(
                        type=types.Type.STRING,
                        description="Optional YYYY-MM-DD historical rate date; omit for latest.",
                    ),
                },
                required=["sql"],
            ),
        ),
        types.FunctionDeclaration(
            name="finalize_sql",
            description=(
                "Use the most recent run_sql result as the final answer. Call "
                "this after a successful database-only query instead of "
                "retyping the rows."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "result_type": types.Schema(
                        type=types.Type.STRING,
                        enum=["scalar", "record", "table"],
                    )
                },
                required=["result_type"],
            ),
        ),
        types.FunctionDeclaration(
            name="get_exchange_rate",
            description=(
                "Get a currency conversion rate from base to target. Omit date "
                "for the latest rate, or pass YYYY-MM-DD for a historical rate. "
                "Optionally pass amount to multiply by the rate, and finalize=true "
                "to submit the scalar answer in one step."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "base": types.Schema(
                        type=types.Type.STRING,
                        description="Source currency code, e.g. EUR.",
                    ),
                    "target": types.Schema(
                        type=types.Type.STRING,
                        description="Target currency code, e.g. USD.",
                    ),
                    "date": types.Schema(
                        type=types.Type.STRING,
                        description="Optional date in YYYY-MM-DD format.",
                    ),
                    "amount": types.Schema(
                        type=types.Type.NUMBER,
                        description="Optional numeric amount to multiply by the rate.",
                    ),
                    "finalize": types.Schema(
                        type=types.Type.BOOLEAN,
                        description="Set true to submit the rate or converted amount immediately.",
                    ),
                    "column_name": types.Schema(
                        type=types.Type.STRING,
                        description="Optional column name when finalize=true.",
                    ),
                },
                required=["base", "target"],
            ),
        ),
        types.FunctionDeclaration(
            name="get_supported_currencies",
            description=(
                "Return currency codes supported by Frankfurter, their full "
                "names, and the total count. Pass symbol or return_count=true "
                "with finalize=true to submit in one step."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "symbol": types.Schema(
                        type=types.Type.STRING,
                        description="Optional 3-letter currency symbol (e.g. CHF) to return its full name.",
                    ),
                    "return_count": types.Schema(
                        type=types.Type.BOOLEAN,
                        description="Set true to return the total count of supported currencies.",
                    ),
                    "finalize": types.Schema(
                        type=types.Type.BOOLEAN,
                        description="Set true to submit the selected value immediately.",
                    ),
                },
            ),
        ),
        types.FunctionDeclaration(
            name="get_location",
            description=(
                "Get the latitude, longitude and display name for a place name. "
                "Pass fields (e.g. ['lat'], ['lon'], or ['lat', 'lon']) with "
                "finalize=true to submit in one step."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "place": types.Schema(
                        type=types.Type.STRING,
                        description="Place name, e.g. Denver, Colorado.",
                    ),
                    "fields": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(
                            type=types.Type.STRING,
                            enum=["lat", "lon", "display_name"],
                        ),
                        description="Fields to return when finalize=true.",
                    ),
                    "finalize": types.Schema(
                        type=types.Type.BOOLEAN,
                        description="Set true to submit the requested location field(s) immediately.",
                    ),
                },
                required=["place"],
            ),
        ),
        types.FunctionDeclaration(
            name="calculate",
            description=(
                "Evaluate a simple arithmetic expression using +, -, *, /, "
                "parentheses and numeric literals. Optionally pass finalize=true "
                "to submit the scalar result immediately."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "expression": types.Schema(
                        type=types.Type.STRING,
                        description="Arithmetic expression, e.g. (162295.48 * 1.0945).",
                    ),
                    "finalize": types.Schema(
                        type=types.Type.BOOLEAN,
                        description="Set true when this computes the final scalar answer.",
                    ),
                    "column_name": types.Schema(
                        type=types.Type.STRING,
                        description="Column name when finalize=true.",
                    ),
                },
                required=["expression"],
            ),
        ),
        _final_answer_declaration(),
    ]


def _final_answer_declaration() -> types.FunctionDeclaration:
    return types.FunctionDeclaration(
        name="final_answer",
        description=(
            "Return the final structured answer. Call exactly once, after all "
            "tool work is complete."
        ),
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "result_type": types.Schema(
                    type=types.Type.STRING,
                    enum=["scalar", "record", "table"],
                ),
                "columns": types.Schema(
                    type=types.Type.ARRAY,
                    items=types.Schema(type=types.Type.STRING),
                ),
                "rows": types.Schema(
                    type=types.Type.ARRAY,
                    items=types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING, nullable=True),
                    ),
                ),
                "source": types.Schema(
                    type=types.Type.STRING,
                    enum=["database", "external", "mixed"],
                ),
            },
            required=["result_type", "columns", "rows", "source"],
        ),
    )


def _build_client() -> genai.Client:
    if not settings.gemini_api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Add it to backend/.env and restart the server."
        )
    try:
        http_options = types.HttpOptions(timeout=20000)
    except Exception:  # older SDKs may not support the timeout field
        http_options = None

    client_kwargs: dict[str, Any] = {"api_key": settings.gemini_api_key}
    if http_options is not None:
        client_kwargs["http_options"] = http_options
    if settings.google_cloud_project:
        client_kwargs["project"] = settings.google_cloud_project
    if settings.google_cloud_location:
        client_kwargs["location"] = settings.google_cloud_location

    use_enterprise = (
        settings.google_genai_use_enterprise
        or settings.google_genai_use_vertexai
    )
    if use_enterprise:
        # google-genai 3.x calls this enterprise=True; older releases used
        # vertexai=True.
        try:
            return genai.Client(enterprise=True, **client_kwargs)
        except TypeError:
            return genai.Client(vertexai=True, **client_kwargs)
    return genai.Client(**client_kwargs)


def _is_retryable(exc: Exception) -> bool:
    """Treat rate limits, timeouts and transient server errors as retryable."""
    message = f"{type(exc).__name__}: {exc}".lower()
    return any(
        token in message
        for token in (
            "429",
            "rate limit",
            "resource_exhausted",
            "503",
            "504",
            "deadline_exceeded",
            "timeout",
            "unavailable",
            "temporarily",
        )
    )


def answer_question(question: str, requested_model: str | None = None) -> dict[str, Any]:
    """Run the tool-calling loop and return a normalised answer payload."""
    client = _build_client()
    model_name = (
        settings.force_gemini_model
        or requested_model
        or settings.gemini_model
    ).strip() or settings.gemini_model

    final_payload: dict[str, Any] | None = None
    last_sql_result: dict[str, Any] | None = None
    used_database = False
    used_external = False

    def current_source() -> str:
        if used_database and used_external:
            return "mixed"
        if used_external:
            return "external"
        return "database"

    def run_sql(
        sql: str,
        finalize: bool = False,
        result_type: str | None = None,
        convert_base: str | None = None,
        convert_target: str | None = None,
        convert_date: str | None = None,
    ) -> dict[str, Any]:
        """Execute a read-only PostgreSQL SELECT/CTE query and return rows.

        Args:
            sql: A single PostgreSQL SELECT or WITH query using the schema above.
            finalize: If true and the query succeeds without truncation, submit immediately.
            result_type: Optional scalar/record/table when finalize=true.
            convert_base: Optional source currency code for mixed conversion.
            convert_target: Optional target currency code for mixed conversion.
            convert_date: Optional YYYY-MM-DD date for historical rate.
        """
        nonlocal last_sql_result, used_database, used_external
        logger.info("run_sql: %s", sql)
        try:
            result = db.execute_sql(sql)
            last_sql_result = result
            used_database = True

            if convert_base and convert_target and result.get("rows") and not result.get("truncated"):
                c_date = convert_date.strip() if isinstance(convert_date, str) and convert_date.strip() else None
                logger.info("run_sql currency conversion: %s -> %s (%s)", convert_base, convert_target, c_date or "latest")
                rate_info = external.get_exchange_rate(convert_base, convert_target, c_date)
                used_external = True
                rate = rate_info["rate"]
                converted_rows: list[list[Any]] = []
                for row in result["rows"]:
                    new_row = list(row)
                    for idx in range(len(new_row) - 1, -1, -1):
                        if isinstance(new_row[idx], (int, float)) and not isinstance(new_row[idx], bool):
                            new_row[idx] = float(new_row[idx]) * rate
                            break
                    converted_rows.append(new_row)
                result["rows"] = converted_rows
                result["exchange_rate"] = rate
                last_sql_result = result

            if finalize and not result.get("truncated") and result.get("rows"):
                chosen_type = (
                    str(result_type).strip().lower()
                    if result_type
                    else _infer_result_type(result["columns"], result["rows"])
                )
                fin = finalize_sql(chosen_type)
                if "error" not in fin:
                    result["finalized"] = True
                else:
                    result["finalize_error"] = fin["error"]
            return result
        except Exception as exc:  # returned to the model so it can correct itself
            logger.warning("run_sql failed: %s", exc)
            last_sql_result = None
            return {"error": f"{type(exc).__name__}: {exc}"}

    def get_exchange_rate(
        base: str,
        target: str,
        date: str | None = None,
        amount: float | None = None,
        finalize: bool = False,
        column_name: str | None = None,
    ) -> dict[str, Any]:
        """Get a currency conversion rate from base to target.

        Args:
            base: Source currency code, e.g. EUR.
            target: Target currency code, e.g. USD.
            date: Optional date in YYYY-MM-DD format; omit for the latest rate.
            amount: Optional numeric amount to multiply by the returned rate.
            finalize: If true, submit the rate or converted amount immediately.
            column_name: Optional column name when finalize=true.
        """
        nonlocal used_external, final_payload
        if date is not None and not str(date).strip():
            date = None
        logger.info("get_exchange_rate: %s -> %s (%s)", base, target, date or "latest")
        try:
            result = external.get_exchange_rate(base, target, date)
            used_external = True
            val: float = result["rate"]
            if amount is not None:
                val = float(amount) * result["rate"]
                result["converted"] = val
            if finalize:
                col = (column_name or "").strip() or (
                    f"amount_{result['target'].lower()}" if amount is not None else "rate"
                )
                final_payload = {
                    "result_type": "scalar",
                    "columns": [col],
                    "rows": [[val]],
                    "source": current_source(),
                }
                result["finalized"] = True
            return result
        except Exception as exc:
            logger.warning("get_exchange_rate failed: %s", exc)
            return {"error": f"{type(exc).__name__}: {exc}"}

    def get_supported_currencies(
        symbol: str | None = None,
        return_count: bool = False,
        finalize: bool = False,
    ) -> dict[str, Any]:
        """Return all supported currency codes, their full names, and the count."""
        nonlocal used_external, final_payload
        logger.info("get_supported_currencies")
        try:
            result = external.get_supported_currencies()
            used_external = True
            if finalize:
                if return_count:
                    final_payload = {
                        "result_type": "scalar",
                        "columns": ["count"],
                        "rows": [[result["count"]]],
                        "source": current_source(),
                    }
                    result["finalized"] = True
                elif symbol and str(symbol).strip():
                    code = str(symbol).strip().upper()
                    name = (result.get("currencies") or {}).get(code)
                    if name is not None:
                        final_payload = {
                            "result_type": "scalar",
                            "columns": ["currency_name"],
                            "rows": [[name]],
                            "source": current_source(),
                        }
                        result["finalized"] = True
            return result
        except Exception as exc:
            logger.warning("get_supported_currencies failed: %s", exc)
            return {"error": f"{type(exc).__name__}: {exc}"}

    def get_location(
        place: str,
        fields: list[str] | None = None,
        finalize: bool = False,
    ) -> dict[str, Any]:
        """Get latitude, longitude, and display name for a place.

        Args:
            place: Place name, e.g. Denver, Colorado.
            fields: Fields to submit when finalize=true (lat, lon, display_name).
            finalize: If true, submit the selected location fields immediately.
        """
        nonlocal used_external, final_payload
        logger.info("get_location: %s", place)
        try:
            result = external.get_location(place)
            used_external = True
            if finalize:
                allowed = {"lat", "lon", "display_name"}
                chosen = [f for f in (fields or ["lat", "lon"]) if f in allowed] or ["lat", "lon"]
                final_payload = {
                    "result_type": "scalar" if len(chosen) == 1 else "record",
                    "columns": chosen,
                    "rows": [[result[f] for f in chosen]],
                    "source": current_source(),
                }
                result["finalized"] = True
            return result
        except Exception as exc:
            logger.warning("get_location failed: %s", exc)
            return {"error": f"{type(exc).__name__}: {exc}"}

    def calculate(
        expression: str,
        finalize: bool = False,
        column_name: str = "value",
    ) -> dict[str, Any]:
        """Evaluate a simple arithmetic expression using +, -, *, /, and parentheses.

        Args:
            expression: Arithmetic expression, e.g. (162295.48 * 1.0945).
            finalize: If true, submit the computed value as a scalar final answer.
            column_name: Column name when finalize=true.
        """
        nonlocal final_payload
        logger.info("calculate: %s", expression)
        try:
            value = _safe_calculate(expression)
            if finalize:
                col = (column_name or "").strip() or "value"
                final_payload = {
                    "result_type": "scalar",
                    "columns": [col],
                    "rows": [[value]],
                    "source": current_source(),
                }
            return {"expression": expression, "value": value}
        except Exception as exc:
            logger.warning("calculate failed: %s", exc)
            return {"error": f"{type(exc).__name__}: {exc}"}

    def finalize_sql(result_type: str) -> dict[str, Any]:
        """Use the most recent run_sql result as the final answer.

        Args:
            result_type: One of scalar, record, table.
        """
        nonlocal final_payload
        if last_sql_result is None:
            return {"error": "No SQL result available; call run_sql first."}

        rows = last_sql_result["rows"]
        columns = last_sql_result["columns"]
        result_type = str(result_type).strip().lower()
        if result_type not in {"scalar", "record", "table"}:
            return {"error": "result_type must be scalar, record, or table."}
        if result_type == "scalar" and (len(rows) != 1 or len(columns) != 1):
            return {
                "error": (
                    "scalar requires exactly one row and one column; "
                    "use record or table for this result."
                )
            }
        if result_type == "record" and len(rows) != 1:
            return {"error": "record requires exactly one row; use table."}

        final_payload = {
            "result_type": result_type,
            "columns": columns,
            "rows": rows,
            "source": current_source(),
        }
        return {"status": "accepted"}

    def final_answer(
        result_type: str,
        columns: list[str],
        rows: list[list],
        source: str,
    ) -> dict[str, Any]:
        """Return the final structured answer.

        Args:
            result_type: One of scalar, record, table.
            columns: Column names for the result.
            rows: Row values for the result.
            source: One of database, external, mixed.
        """
        nonlocal final_payload
        final_payload = {
            "result_type": result_type,
            "columns": columns,
            "rows": rows,
            "source": source,
        }
        return {"status": "accepted"}

    tool = types.Tool(function_declarations=_tool_declarations())
    prompt = SYSTEM_PROMPT.replace("{schema}", db.get_schema_text()).replace(
        "{reference_date}", settings.reference_date
    )

    contents: list[types.Content] = [
        types.Content(role="user", parts=[types.Part.from_text(text=question)])
    ]

    config_kwargs: dict[str, Any] = {
        "system_instruction": prompt,
        "tools": [tool],
        "temperature": 0.0,
    }
    if settings.gemini_thinking_level and hasattr(types, "ThinkingConfig"):
        config_kwargs["thinking_config"] = types.ThinkingConfig(
            thinking_level=settings.gemini_thinking_level
        )
    config = types.GenerateContentConfig(**config_kwargs)

    start_time = time.monotonic()
    deadline = start_time + settings.agent_timeout_seconds

    def _http_options(timeout_ms: int) -> types.HttpOptions:
        kwargs: dict[str, Any] = {"timeout": timeout_ms}
        if hasattr(types, "HttpRetryOptions"):
            # Disable SDK-level tenacity retries so we stay inside the request
            # deadline and can fail over immediately to a fallback model.
            kwargs["retry_options"] = types.HttpRetryOptions(attempts=1)
        return types.HttpOptions(**kwargs)

    def generate(model: str, allow_retry: bool = True) -> types.GenerateContentResponse:
        attempts = 3 if allow_retry else 1
        for attempt in range(attempts):
            remaining_ms = int((deadline - time.monotonic()) * 1000)
            if remaining_ms <= 2000:
                raise TimeoutError("Agent wall-clock budget exhausted before LLM call")
            call_timeout_ms = min(12000, remaining_ms - 1000)
            call_config = config.model_copy(
                update={"http_options": _http_options(call_timeout_ms)}
            )
            try:
                return client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=call_config,
                )
            except Exception as exc:
                delay = attempt + 1
                remaining = deadline - time.monotonic()
                if (
                    attempt == attempts - 1
                    or not _is_retryable(exc)
                    or remaining <= delay + 4
                ):
                    raise
                logger.warning(
                    "Gemini call failed (%s); retrying in %ss", exc, delay
                )
                time.sleep(delay)
        raise RuntimeError("Gemini call did not return a response")

    for step in range(settings.max_agent_steps):
        if time.monotonic() >= deadline:
            logger.warning("agent deadline exceeded after %s steps", step)
            break
        logger.info("agent step %s/%s", step + 1, settings.max_agent_steps)
        fallback_model = settings.fallback_gemini_model
        can_fallback = bool(fallback_model and fallback_model != model_name)
        try:
            response = generate(model_name, allow_retry=not can_fallback)
        except Exception as exc:
            if can_fallback and deadline - time.monotonic() > 4:
                logger.warning(
                    "model %s failed (%s); switching to %s",
                    model_name,
                    exc,
                    fallback_model,
                )
                model_name = fallback_model
                response = generate(model_name, allow_retry=True)
            else:
                raise

        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            raise RuntimeError("Gemini returned no candidates")
        candidate = candidates[0]
        model_content = candidate.content
        if model_content is not None:
            contents.append(model_content)

        function_calls = getattr(response, "function_calls", None) or []
        if not function_calls:
            # The model may have answered as text (possibly JSON).
            try:
                text = response.text or ""
            except Exception:
                text = ""
            logger.info("agent returned text: %s", text[:500])
            parsed = _extract_json(text)
            if parsed and {"result_type", "rows"} <= set(parsed):
                final_payload = parsed
                break
            if last_sql_result is not None:
                final_payload = {
                    "result_type": _infer_result_type(
                        last_sql_result["columns"], last_sql_result["rows"]
                    ),
                    "columns": last_sql_result["columns"],
                    "rows": last_sql_result["rows"],
                    "source": current_source(),
                }
                break
            raise RuntimeError(f"LLM did not return a usable answer: {text[:500]}")

        tool_parts: list[types.Part] = []
        for call in function_calls:
            name = call.name or ""
            try:
                args = dict(call.args or {})
            except Exception:
                args = {}
            logger.info("tool call: %s %s", name, args)
            call_id = getattr(call, "id", None)

            if name == "final_answer":
                try:
                    final_payload = dict(args)
                    return _normalise_final(
                        final_payload, source_default=current_source()
                    )
                except Exception as exc:
                    result = {
                        "error": f"Invalid final_answer arguments: {type(exc).__name__}: {exc}"
                    }
            else:
                try:
                    if name == "run_sql":
                        result = run_sql(**args)
                    elif name == "finalize_sql":
                        result = finalize_sql(**args)
                    elif name == "get_exchange_rate":
                        result = get_exchange_rate(**args)
                    elif name == "get_supported_currencies":
                        result = get_supported_currencies(**args)
                    elif name == "get_location":
                        result = get_location(**args)
                    elif name == "calculate":
                        result = calculate(**args)
                    else:
                        result = {"error": f"Unknown tool: {name}"}
                except TypeError as exc:
                    logger.warning("invalid arguments for %s: %s", name, exc)
                    result = {
                        "error": f"Invalid arguments for {name}: {type(exc).__name__}: {exc}"
                    }
                except Exception as exc:
                    logger.warning("tool %s failed: %s", name, exc)
                    result = {"error": f"{type(exc).__name__}: {exc}"}

            try:
                tool_part = types.Part.from_function_response(
                    name=name,
                    response={"result": result},
                    id=call_id,
                )
            except TypeError:  # older SDKs do not accept function-call IDs
                tool_part = types.Part.from_function_response(
                    name=name,
                    response={"result": result},
                )
            tool_parts.append(tool_part)

        if tool_parts:
            contents.append(types.Content(role="user", parts=tool_parts))

        if final_payload is not None:
            break

    if final_payload is None:
        if last_sql_result is not None:
            final_payload = {
                "result_type": _infer_result_type(
                    last_sql_result["columns"], last_sql_result["rows"]
                ),
                "columns": last_sql_result["columns"],
                "rows": last_sql_result["rows"],
                "source": current_source(),
            }
        else:
            raise RuntimeError("The agent did not produce a final answer")

    return _normalise_final(final_payload, source_default=current_source())
