"""Machine-readable report contract for MAFM-Audit v1."""

from __future__ import annotations


def report_json_schema() -> dict:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://github.com/1186592936/inner-ear-mapping-aware-benchmark/blob/main/schema/mafm_audit_report_v1.schema.json",
        "title": "MAFM-Audit standardized report",
        "type": "object",
        "additionalProperties": False,
        "required": [
            "schema_version",
            "software",
            "tool_version",
            "generated_at_utc",
            "root",
            "strict",
            "status",
            "report_index",
            "evidence_tables",
            "required_fields",
            "primary_outcomes",
            "warnings",
            "errors",
        ],
        "properties": {
            "schema_version": {"const": "mafm-audit-report/1.0"},
            "software": {"const": "MAFM-Audit"},
            "tool_version": {"type": "string"},
            "generated_at_utc": {"type": "string"},
            "root": {"type": "string"},
            "strict": {"type": "boolean"},
            "status": {"enum": ["PASS", "PASS_WITH_WARNINGS", "FAIL"]},
            "report_index": {"type": "string"},
            "evidence_tables": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "report_section",
                        "role",
                        "source_path",
                        "output_file",
                        "required",
                        "present",
                        "bytes",
                        "rows",
                        "columns",
                        "sha256",
                    ],
                    "properties": {
                        "report_section": {"type": "string"},
                        "role": {"type": "string"},
                        "source_path": {"type": "string"},
                        "output_file": {"type": "string"},
                        "required": {"type": "boolean"},
                        "present": {"type": "boolean"},
                        "bytes": {"type": ["integer", "null"]},
                        "rows": {"type": ["integer", "null"]},
                        "columns": {"type": ["integer", "null"]},
                        "sha256": {"type": ["string", "null"]},
                    },
                },
            },
            "required_fields": {
                "type": "object",
                "additionalProperties": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "primary_outcomes": {
                "type": "array",
                "items": {"type": "string"},
            },
            "warnings": {
                "type": "array",
                "items": {"type": "string"},
            },
            "errors": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
    }

