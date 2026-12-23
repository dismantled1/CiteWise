"""Strict read-only DuckDB SQL lexer and validator for tabular queries."""

from __future__ import annotations

import re

import duckdb


class TabularError(Exception):
    """Base exception for tabular DuckDB query failures."""


class SQLValidationError(TabularError):
    """Raised when a generated SQL query violates safety or syntax rules."""


# ── Identifiers & allow-lists ─────────────────────────────────────

_RESERVED_KEYWORDS = {
    "all",
    "alter",
    "and",
    "as",
    "asc",
    "attach",
    "between",
    "by",
    "call",
    "case",
    "cast",
    "check",
    "column",
    "copy",
    "create",
    "cross",
    "default",
    "delete",
    "desc",
    "describe",
    "detach",
    "distinct",
    "drop",
    "else",
    "end",
    "except",
    "exists",
    "explain",
    "false",
    "fetch",
    "for",
    "from",
    "full",
    "grant",
    "group",
    "having",
    "in",
    "index",
    "inner",
    "insert",
    "install",
    "intersect",
    "into",
    "is",
    "join",
    "left",
    "like",
    "limit",
    "load",
    "merge",
    "natural",
    "not",
    "null",
    "offset",
    "on",
    "or",
    "order",
    "outer",
    "pragma",
    "primary",
    "references",
    "replace",
    "revoke",
    "right",
    "select",
    "set",
    "show",
    "summarize",
    "table",
    "then",
    "to",
    "true",
    "truncate",
    "union",
    "unique",
    "update",
    "using",
    "values",
    "view",
    "when",
    "where",
    "with",
}

_BLOCKED_DDL_DML_KEYWORDS = {
    "alter",
    "attach",
    "call",
    "checkpoint",
    "copy",
    "create",
    "delete",
    "detach",
    "drop",
    "export",
    "grant",
    "import",
    "insert",
    "install",
    "load",
    "merge",
    "pragma",
    "reset",
    "revoke",
    "set",
    "truncate",
    "update",
    "vacuum",
}

# Strict allow-list of pure analytical, scalar, string, date, math, and window functions.
_ALLOWED_FUNCTIONS = {
    # Aggregates & stats
    "any_value",
    "approx_count_distinct",
    "avg",
    "corr",
    "count",
    "count_if",
    "covar_pop",
    "covar_samp",
    "first",
    "group_concat",
    "last",
    "max",
    "mean",
    "median",
    "min",
    "mode",
    "percentile_cont",
    "percentile_disc",
    "quantile",
    "quantile_cont",
    "quantile_disc",
    "stddev",
    "stddev_pop",
    "stddev_samp",
    "string_agg",
    "sum",
    "var_pop",
    "var_samp",
    "variance",
    # Math
    "abs",
    "ceil",
    "ceiling",
    "floor",
    "greatest",
    "least",
    "ln",
    "log",
    "log10",
    "mod",
    "pow",
    "power",
    "round",
    "sign",
    "sqrt",
    "trunc",
    # Null / control / type
    "cast",
    "coalesce",
    "if",
    "ifnull",
    "nullif",
    "try_cast",
    "typeof",
    # Safe strings (excludes repeat/lpad/rpad memory amplification)
    "char_length",
    "concat",
    "concat_ws",
    "contains",
    "ends_with",
    "ilike",
    "instr",
    "left",
    "len",
    "length",
    "lower",
    "ltrim",
    "replace",
    "right",
    "rtrim",
    "starts_with",
    "strpos",
    "substr",
    "substring",
    "trim",
    "upper",
    # Dates / times
    "date_diff",
    "date_part",
    "date_trunc",
    "day",
    "dayofweek",
    "dayofyear",
    "extract",
    "hour",
    "minute",
    "month",
    "second",
    "strftime",
    "strptime",
    "week",
    "year",
    # Window functions
    "cume_dist",
    "dense_rank",
    "first_value",
    "lag",
    "last_value",
    "lead",
    "ntile",
    "percent_rank",
    "rank",
    "row_number",
    # SQL clause keywords that can appear immediately before "("
    "and",
    "as",
    "between",
    "by",
    "case",
    "else",
    "except",
    "exists",
    "filter",
    "from",
    "having",
    "in",
    "intersect",
    "is",
    "join",
    "not",
    "on",
    "or",
    "over",
    "select",
    "then",
    "union",
    "using",
    "values",
    "when",
    "where",
    "with",
}

_SQL_CAST_TYPES = {
    "bigint",
    "char",
    "decimal",
    "double",
    "float",
    "int",
    "integer",
    "numeric",
    "real",
    "smallint",
    "tinyint",
    "varchar",
}

_BLOCKED_SCHEMAS = {
    "information_schema",
    "main",
    "memory",
    "pg_catalog",
    "session_ro",
    "system",
    "temp",
}

_IDENT_RE = re.compile(r"[^a-z0-9_]+")
_DOLLAR_TAG_RE = re.compile(r"\$[a-zA-Z_0-9]*\$")
_FUNC_CALL_RE = re.compile(r'\b([a-zA-Z_"][a-zA-Z0-9_."]*)\s*\(')
_TRAILING_LIMIT_RE = re.compile(
    r"\bLIMIT\s+(\d+)(?:\s+OFFSET\s+(\d+))?\s*$",
    re.IGNORECASE,
)
_TABLE_REF_COUNT_RE = re.compile(r"\b(?:JOIN)\b", re.IGNORECASE)
_ALIAS_DECL_RE = re.compile(
    r"\b(?:FROM|JOIN)\s+(?:\"[^\"]+\"|[a-zA-Z_][a-zA-Z0-9_]*)\s+"
    r"(?:AS\s+)?([a-zA-Z_][a-zA-Z0-9_]*)",
    re.IGNORECASE,
)
_NON_ALIAS_KEYWORDS = {
    "cross",
    "except",
    "full",
    "group",
    "having",
    "inner",
    "intersect",
    "join",
    "left",
    "limit",
    "natural",
    "offset",
    "on",
    "order",
    "outer",
    "right",
    "select",
    "union",
    "using",
    "where",
}


def escape_sql_literal(value: str) -> str:
    """Escape single quotes inside a SQL string literal."""
    return value.replace("'", "''")


def sanitize_table_name(
    sheet_name: str,
    file_stem: str = "",
    existing_tables: set[str] | None = None,
) -> str:
    """Convert a sheet or file name into a safe, unique DuckDB SQL identifier."""
    used = existing_tables or set()

    def _clean(raw: str) -> str:
        cleaned = _IDENT_RE.sub("_", raw.strip().lower()).strip("_")
        if not cleaned:
            cleaned = "sheet"
        if cleaned[0].isdigit():
            cleaned = f"t_{cleaned}"
        if cleaned in _RESERVED_KEYWORDS:
            cleaned = f"{cleaned}_tbl"
        return cleaned

    base = _clean(sheet_name)
    if base not in used:
        return base

    if file_stem:
        prefixed = _clean(f"{file_stem}_{base}")
        if prefixed not in used:
            return prefixed
        base = prefixed

    counter = 2
    while f"{base}_{counter}" in used:
        counter += 1
    return f"{base}_{counter}"


def _scan_sql(
    sql: str,
    *,
    mask_double_quotes: bool = False,
) -> tuple[str, list[tuple[int, int, str]]]:
    """Lex *sql* handling nested ``/* */``, ``--``, ``$tag$...$tag$``, ``'...'``, and ``"..."``.

    Returns ``(masked_sql, token_spans)`` where each span is ``(orig_start, orig_end, kind)``
    with ``kind`` in ``{"code", "comment", "string", "ident", "semicolon"}``.
    Raises ``SQLValidationError`` on unterminated comments or quoted literals.
    """
    out: list[str] = []
    spans: list[tuple[int, int, str]] = []
    i = 0
    n = len(sql)

    while i < n:
        ch = sql[i]

        # Line comment: -- ... \n
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            newline = sql.find("\n", i + 2)
            end = n if newline == -1 else newline
            spans.append((i, end, "comment"))
            out.append(" ")
            i = end
            continue

        # Nested block comment: /* ... /* ... */ ... */ (matches DuckDB grammar)
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                if sql[j] == "/" and j + 1 < n and sql[j + 1] == "*":
                    depth += 1
                    j += 2
                elif sql[j] == "*" and j + 1 < n and sql[j + 1] == "/":
                    depth -= 1
                    j += 2
                else:
                    j += 1
            if depth != 0:
                raise SQLValidationError("Unterminated SQL block comment.")
            spans.append((i, j, "comment"))
            out.append(" ")
            i = j
            continue

        # Dollar-quoted string literal: $$...$$ or $tag$...$tag$
        if ch == "$":
            tag_match = _DOLLAR_TAG_RE.match(sql, i)
            if tag_match:
                tag = tag_match.group(0)
                end = sql.find(tag, tag_match.end())
                if end == -1:
                    raise SQLValidationError("Unterminated dollar-quoted string literal.")
                j = end + len(tag)
                spans.append((i, j, "string"))
                out.append("''")
                i = j
                continue

        # Single-quoted string literal: '...' with '' escaping
        if ch == "'":
            j = i + 1
            closed = False
            while j < n:
                if sql[j] == "'":
                    if j + 1 < n and sql[j + 1] == "'":
                        j += 2
                        continue
                    closed = True
                    j += 1
                    break
                j += 1
            if not closed:
                raise SQLValidationError("Unterminated SQL string literal.")
            spans.append((i, j, "string"))
            out.append("''")
            i = j
            continue

        # Double-quoted identifier: "..." with "" escaping
        if ch == '"':
            j = i + 1
            closed = False
            while j < n:
                if sql[j] == '"':
                    if j + 1 < n and sql[j + 1] == '"':
                        j += 2
                        continue
                    closed = True
                    j += 1
                    break
                j += 1
            if not closed:
                raise SQLValidationError("Unterminated SQL quoted identifier.")
            spans.append((i, j, "ident"))
            out.append('""' if mask_double_quotes else sql[i:j])
            i = j
            continue

        if ch == ";":
            spans.append((i, i + 1, "semicolon"))
            out.append(ch)
            i += 1
            continue

        if ch.isspace():
            spans.append((i, i + 1, "ws"))
            out.append(ch)
            i += 1
            continue

        spans.append((i, i + 1, "code"))
        out.append(ch)
        i += 1

    return "".join(out), spans


def _strip_trailing_comments_and_semicolon(sql: str) -> str:
    """Safely strip trailing whitespace, comments, and at most one trailing semicolon."""
    _masked, spans = _scan_sql(sql, mask_double_quotes=False)
    end_idx = len(spans)
    saw_semicolon = False
    while end_idx > 0:
        _s, _e, kind = spans[end_idx - 1]
        if kind in ("ws", "comment"):
            end_idx -= 1
            continue
        if kind == "semicolon" and not saw_semicolon:
            saw_semicolon = True
            end_idx -= 1
            continue
        break
    if end_idx == 0:
        return ""
    cutoff = spans[end_idx - 1][1]
    return sql[:cutoff].rstrip()


def _strip_parenthesized_groups(sql_no_strings: str) -> str:
    """Replace balanced ``(...)`` groups with ``()`` to inspect top-level clauses."""
    out: list[str] = []
    depth = 0
    for ch in sql_no_strings:
        if ch == "(":
            if depth == 0:
                out.append("()")
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def _count_from_table_items(sql_no_strings: str) -> int:
    """Count total table references across comma-joins and JOIN clauses (DoS guard)."""
    join_count = len(_TABLE_REF_COUNT_RE.findall(sql_no_strings))
    comma_refs = 0
    for match in re.finditer(
        r"\bFROM\b(.+?)(?=\b(?:WHERE|GROUP|HAVING|ORDER|LIMIT|UNION|INTERSECT|EXCEPT|SET)\b|$)",
        sql_no_strings,
        re.IGNORECASE | re.DOTALL,
    ):
        from_clause = _strip_parenthesized_groups(match.group(1))
        # Count comma-separated relations outside JOIN clauses
        comma_refs += from_clause.count(",")
    return join_count + comma_refs


def validate_sql(
    sql: str,
    allowed_tables: set[str],
    *,
    conn: duckdb.DuckDBPyConnection | None = None,
    max_rows: int = 50,
    max_offset: int = 1000,
    max_joins: int = 5,
    max_sql_length: int = 4000,
    max_paren_depth: int = 12,
) -> tuple[str, list[str]]:
    """Validate an LLM-generated SQL query against strict read-only safety rules.

    Checks enforced:
    1. Non-empty single statement (``SELECT`` or ``WITH ... SELECT`` only), no ``;``.
    2. Nested block comments and ``$tag$...$tag$`` literals lexed accurately.
    3. No dangerous DDL/DML keywords outside string literals/identifiers.
    4. Strict function allow-list (blocks file, external, metadata, and DoS functions).
    5. No blocked catalog/system schemas (allowing table aliases named e.g. ``main``).
    6. Join/comma-product count capped at *max_joins*.
    7. Trailing outer ``LIMIT N [OFFSET M]`` with ``1 <= N <= max_rows``, ``M <= max_offset``.
    8. Every referenced table belongs to *allowed_tables* (and >= 1 table is queried).
    """
    cleaned = sql.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    if not cleaned:
        raise SQLValidationError("SQL query cannot be empty.")
    if "\x00" in cleaned:
        raise SQLValidationError("SQL query must not contain null bytes.")
    if len(cleaned) > max_sql_length:
        raise SQLValidationError(f"SQL query exceeds maximum length ({max_sql_length} chars).")

    if not allowed_tables:
        raise SQLValidationError("No tabular tables are loaded to query.")

    final_sql = _strip_trailing_comments_and_semicolon(cleaned)
    if not final_sql:
        raise SQLValidationError("SQL query cannot be empty.")

    no_strings_keep_ident, _ = _scan_sql(final_sql, mask_double_quotes=False)
    no_strings_or_ident, _ = _scan_sql(final_sql, mask_double_quotes=True)

    depth = 0
    for ch in no_strings_or_ident:
        if ch == "(":
            depth += 1
            if depth > max_paren_depth:
                raise SQLValidationError(
                    f"SQL query exceeds maximum nesting depth ({max_paren_depth})."
                )
        elif ch == ")":
            depth = max(0, depth - 1)

    trimmed_body = no_strings_or_ident.strip()
    if not trimmed_body:
        raise SQLValidationError("SQL query cannot be empty.")
    if ";" in trimmed_body:
        raise SQLValidationError("Multiple SQL statements are not allowed.")

    lead = trimmed_body.lstrip()
    if not re.match(r"^(?:SELECT|WITH)\b", lead, re.IGNORECASE):
        raise SQLValidationError("Only a single SELECT statement (or WITH ... SELECT) is allowed.")

    # Parse via DuckDB C++ parser to confirm exact statement count and type
    try:
        statements = duckdb.extract_statements(final_sql)
    except duckdb.Error as exc:
        raise SQLValidationError(f"SQL syntax error: {exc}") from exc

    if len(statements) != 1:
        raise SQLValidationError("Only a single SELECT statement is allowed.")
    if statements[0].type != duckdb.StatementType.SELECT:
        raise SQLValidationError(
            f"Disallowed SQL statement type: {statements[0].type.name}. Only SELECT is allowed."
        )

    # Scan unquoted tokens for DDL/DML keywords
    for token in re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", no_strings_or_ident):
        if token.lower() in _BLOCKED_DDL_DML_KEYWORDS:
            raise SQLValidationError(f"Disallowed SQL keyword: {token.upper()}.")

    # Extract declared table aliases so e.g. `FROM planets main` does not trigger schema block
    declared_aliases: set[str] = set()
    for am in _ALIAS_DECL_RE.finditer(no_strings_keep_ident):
        alias = am.group(1).strip('"').lower()
        if alias not in _NON_ALIAS_KEYWORDS:
            declared_aliases.add(alias)

    # Reject blocked catalog / system schemas (ignore identifiers declared as table aliases)
    for schema_tok in re.findall(r'\b([a-zA-Z_"][a-zA-Z0-9_"]*)\s*\.', no_strings_keep_ident):
        clean_schema = schema_tok.strip('"').lower()
        if clean_schema in _BLOCKED_SCHEMAS and clean_schema not in declared_aliases:
            raise SQLValidationError(f"Access to system schema '{clean_schema}' is not allowed.")

    # Also block multi-part `catalog.schema.table` even when an alias has a matching name
    if re.search(
        r"\b(?:memory|session_ro|temp|system|information_schema|pg_catalog)\s*\.\s*"
        r'[a-zA-Z_"][a-zA-Z0-9_"]*\s*\.',
        no_strings_keep_ident,
        re.IGNORECASE,
    ):
        raise SQLValidationError("Qualified catalog/schema table references are not allowed.")

    # Strict function allow-list (checks both unquoted and double-quoted calls)
    for match in _FUNC_CALL_RE.finditer(no_strings_keep_ident):
        raw_fn = match.group(1)
        fn_name = raw_fn.strip('"').lower()
        if "." in raw_fn:
            raise SQLValidationError(f"Schema-qualified function '{raw_fn}()' is not allowed.")
        if fn_name in _SQL_CAST_TYPES:
            prefix = no_strings_keep_ident[: match.start()].rstrip()
            if re.search(r"(?:\bAS|::)\s*$", prefix, re.IGNORECASE):
                continue
        if fn_name not in _ALLOWED_FUNCTIONS:
            raise SQLValidationError(
                f"Disallowed function '{raw_fn}()'. Only approved analytical functions are allowed."
            )

    # Guard against excessive cross-join DoS
    if _count_from_table_items(no_strings_or_ident) > max_joins:
        raise SQLValidationError(f"Query exceeds maximum allowed joins ({max_joins}).")

    # Verify outer LIMIT N [OFFSET M] strictly at the end of the query
    outer_sql = _strip_parenthesized_groups(trimmed_body).rstrip()
    limit_match = _TRAILING_LIMIT_RE.search(outer_sql)
    if not limit_match:
        raise SQLValidationError(
            f"SQL query must end with a literal LIMIT clause (1 to {max_rows})."
        )
    limit_val = int(limit_match.group(1))
    if limit_val < 1 or limit_val > max_rows:
        raise SQLValidationError(f"LIMIT must be between 1 and {max_rows} (got {limit_val}).")
    if limit_match.group(2) is not None:
        offset_val = int(limit_match.group(2))
        if offset_val > max_offset:
            raise SQLValidationError(
                f"OFFSET must be between 0 and {max_offset} (got {offset_val})."
            )

    # Allow-list check for referenced tables using DuckDB's binder/parser
    allowed_lookup = {name.lower(): name for name in allowed_tables}
    inspect_conn = conn or duckdb.connect(":memory:", config={"enable_external_access": False})
    owns_conn = conn is None
    try:
        referenced_raw = inspect_conn.get_table_names(final_sql)
    except duckdb.Error as exc:
        raise SQLValidationError(f"Invalid table or query reference: {exc}") from exc
    finally:
        if owns_conn:
            inspect_conn.close()

    if not referenced_raw:
        raise SQLValidationError(
            "Query must reference at least one registered table from the allow-list."
        )

    disallowed = [t for t in sorted(referenced_raw) if t.lower() not in allowed_lookup]
    if disallowed:
        raise SQLValidationError(
            f"Unknown or disallowed table(s): {', '.join(disallowed)}. "
            f"Allowed tables: {', '.join(sorted(allowed_tables))}."
        )

    used_tables = list(dict.fromkeys(allowed_lookup[t.lower()] for t in sorted(referenced_raw)))
    return final_sql, used_tables
