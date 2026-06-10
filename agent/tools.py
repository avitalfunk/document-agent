from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any, Optional

DOCUMENTS_DIR = Path(__file__).parent.parent / "documents"

TOOL_DEFINITIONS = [
    {
        "name": "list_documents",
        "description": (
            "List all documents in the collection. Returns filenames, sizes, and file types. "
            "Call this first when you don't know what documents are available."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "read_document",
        "description": (
            "Read the full text content of a document. Suitable for markdown, plain-text, "
            "and JSON files. For structured CSV analysis, prefer analyze_csv which handles "
            "data inconsistencies and computes aggregates."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "Filename to read (e.g., 'meetings.md', 'config.json')",
                }
            },
            "required": ["filename"],
        },
    },
    {
        "name": "search_document",
        "description": (
            "Search for a keyword or phrase within a specific document. "
            "Returns matching lines with line numbers. Case-insensitive. "
            "Use this to find specific mentions without reading the entire file."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "The filename to search within",
                },
                "query": {
                    "type": "string",
                    "description": "Keyword or phrase to find (case-insensitive)",
                },
            },
            "required": ["filename", "query"],
        },
    },
    {
        "name": "analyze_csv",
        "description": (
            "Parse and analyze a CSV file with automatic data cleaning. "
            "Handles common issues: currency symbols in numeric fields ($49.00), "
            "missing values, inconsistent region casing, and blank entries. "
            "Returns row counts, revenue/unit totals by status, a data quality report, "
            "and an optional group-by breakdown."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "The CSV filename to analyze",
                },
                "group_by": {
                    "type": "string",
                    "description": (
                        "Optional: column to group results by "
                        "(e.g., 'region', 'product', 'sales_rep', 'status')"
                    ),
                },
            },
            "required": ["filename"],
        },
    },
]


def _safe_path(filename: str) -> Path:
    resolved = (DOCUMENTS_DIR / filename).resolve()
    if not str(resolved).startswith(str(DOCUMENTS_DIR.resolve())):
        raise PermissionError(f"Access denied: '{filename}' is outside the documents directory")
    return resolved


def list_documents() -> dict[str, Any]:
    files = []
    for path in sorted(DOCUMENTS_DIR.iterdir()):
        if path.is_file() and not path.name.startswith("."):
            files.append(
                {
                    "filename": path.name,
                    "extension": path.suffix.lstrip(".") or "none",
                    "size_bytes": path.stat().st_size,
                }
            )
    return {"documents": files, "count": len(files)}


def read_document(filename: str) -> dict[str, Any]:
    try:
        path = _safe_path(filename)
    except PermissionError as e:
        return {"error": str(e)}

    if not path.exists():
        available = sorted(p.name for p in DOCUMENTS_DIR.iterdir() if p.is_file())
        return {"error": f"Document '{filename}' not found", "available_documents": available}

    content = path.read_text(encoding="utf-8")
    return {
        "filename": filename,
        "content": content,
        "lines": content.count("\n") + 1,
        "size_bytes": len(content.encode("utf-8")),
    }


def search_document(filename: str, query: str) -> dict[str, Any]:
    try:
        path = _safe_path(filename)
    except PermissionError as e:
        return {"error": str(e)}

    if not path.exists():
        return {"error": f"Document '{filename}' not found"}

    content = path.read_text(encoding="utf-8")
    q_lower = query.lower()
    matches = [
        {"line_number": i + 1, "line": line.rstrip()}
        for i, line in enumerate(content.splitlines())
        if q_lower in line.lower()
    ]
    return {
        "filename": filename,
        "query": query,
        "match_count": len(matches),
        "matches": matches,
    }


def _parse_number(value: str) -> Optional[float]:
    """Parse a numeric string, tolerating a leading $ and missing decimals."""
    if not value or not value.strip():
        return None
    cleaned = value.strip().lstrip("$").replace(",", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def analyze_csv(filename: str, group_by: Optional[str] = None) -> dict[str, Any]:
    try:
        path = _safe_path(filename)
    except PermissionError as e:
        return {"error": str(e)}

    if not path.exists():
        return {"error": f"Document '{filename}' not found"}

    if path.suffix.lower() != ".csv":
        return {"error": f"'{filename}' is not a CSV file — use read_document for other formats"}

    content = path.read_text(encoding="utf-8")
    reader = csv.DictReader(io.StringIO(content))
    rows = list(reader)
    columns = list(reader.fieldnames or [])

    issues: list[str] = []
    parsed: list[dict[str, Any]] = []

    for row_num, row in enumerate(rows, start=2):  # row 1 is the header
        p: dict[str, Any] = {k: (v.strip() if v else "") for k, v in row.items()}

        # Normalize region casing
        region_raw = p.get("region", "")
        region_normalized = region_raw.title()
        if region_raw and region_raw != region_normalized:
            issues.append(
                f"Row {row_num}: region '{region_raw}' has inconsistent casing — normalized to '{region_normalized}'"
            )
            p["region"] = region_normalized

        # Parse units_sold
        units_raw = p.get("units_sold", "")
        if not units_raw:
            p["units_sold_parsed"] = None
            issues.append(
                f"Row {row_num}: missing units_sold for {p.get('product', '?')} "
                f"({p.get('sales_rep', 'unknown rep') or 'unknown rep'})"
            )
        else:
            units = _parse_number(units_raw)
            p["units_sold_parsed"] = int(units) if units is not None else None
            if units is None:
                issues.append(f"Row {row_num}: cannot parse units_sold '{units_raw}'")

        # Parse unit_price (may carry a $ prefix)
        price_raw = p.get("unit_price", "")
        if price_raw.startswith("$"):
            issues.append(
                f"Row {row_num}: unit_price '{price_raw}' has currency symbol — parsed as {price_raw.lstrip('$')}"
            )
        price = _parse_number(price_raw)
        if price is None and price_raw:
            issues.append(f"Row {row_num}: cannot parse unit_price '{price_raw}'")
        p["unit_price_parsed"] = price

        # Flag missing sales_rep
        if not p.get("sales_rep"):
            issues.append(
                f"Row {row_num}: missing sales_rep for {p.get('product', '?')} in {p.get('region', '?')}"
            )

        # Compute line total (in stated currency — no FX conversion)
        if p["units_sold_parsed"] is not None and p["unit_price_parsed"] is not None:
            p["line_total"] = round(p["units_sold_parsed"] * p["unit_price_parsed"], 2)
        else:
            p["line_total"] = None

        parsed.append(p)

    # Aggregate by status
    by_status: dict[str, dict[str, Any]] = {}
    for row in parsed:
        status = (row.get("status") or "unknown").lower()
        bucket = by_status.setdefault(status, {"count": 0, "revenue": 0.0, "units": 0})
        bucket["count"] += 1
        if row["line_total"] is not None:
            bucket["revenue"] += row["line_total"]
        if row["units_sold_parsed"] is not None:
            bucket["units"] += row["units_sold_parsed"]

    for bucket in by_status.values():
        bucket["revenue"] = round(bucket["revenue"], 2)

    result: dict[str, Any] = {
        "filename": filename,
        "total_rows": len(rows),
        "columns": columns,
        "status_breakdown": by_status,
        "data_quality_issues": issues,
        "issue_count": len(issues),
    }

    if group_by:
        col_lower = group_by.strip().lower()
        col_map = {c.lower(): c for c in columns}
        actual_col = col_map.get(col_lower)

        if actual_col is None:
            result["group_by_error"] = (
                f"Column '{group_by}' not found. Available columns: {columns}"
            )
        else:
            groups: dict[str, dict[str, Any]] = {}
            for row in parsed:
                key = row.get(actual_col) or "(blank)"
                bucket = groups.setdefault(
                    key, {"count": 0, "revenue": 0.0, "units": 0, "statuses": {}}
                )
                bucket["count"] += 1
                if row["line_total"] is not None:
                    bucket["revenue"] += row["line_total"]
                if row["units_sold_parsed"] is not None:
                    bucket["units"] += row["units_sold_parsed"]
                s = row.get("status", "unknown")
                bucket["statuses"][s] = bucket["statuses"].get(s, 0) + 1

            for bucket in groups.values():
                bucket["revenue"] = round(bucket["revenue"], 2)

            result["group_by"] = actual_col
            result["groups"] = dict(sorted(groups.items()))

    return result


def dispatch(name: str, inputs: dict[str, Any]) -> Any:
    if name == "list_documents":
        return list_documents()
    elif name == "read_document":
        return read_document(**inputs)
    elif name == "search_document":
        return search_document(**inputs)
    elif name == "analyze_csv":
        return analyze_csv(**inputs)
    else:
        return {"error": f"Unknown tool: '{name}'"}
