import json
import re
from typing import Any

from jsonschema import ValidationError, validate

_PII_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL_REDACTED]"),
    # Run Aadhaar (12 digits) before phone (10 digits) so it is not partially matched.
    ("aadhaar", re.compile(r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)"), "[AADHAAR_REDACTED]"),
    ("pan", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[PAN_REDACTED]"),
    ("phone", re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)"), "[PHONE_REDACTED]"),
)


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}
    result = text
    for label, pattern, replacement in _PII_PATTERNS:
        result, n = pattern.subn(replacement, result)
        if n > 0:
            counts[label] = n
    return result, counts


def redact_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Return a copy of messages with PII redacted in text content and total replacement count."""
    redacted: list[dict[str, Any]] = []
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            clean, counts = redact_pii(content)
            total += sum(counts.values())
            redacted.append({**msg, "content": clean})
        elif isinstance(content, list):
            clean_parts: list[Any] = []
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    clean_text, counts = redact_pii(part["text"])
                    total += sum(counts.values())
                    clean_parts.append({**part, "text": clean_text})
                else:
                    clean_parts.append(part)
            redacted.append({**msg, "content": clean_parts})
        else:
            redacted.append(msg)
    return redacted, total


def check_blocked_topics(messages: list[dict[str, Any]], blocked_topics: list[str]) -> str | None:
    """Return the first blocked topic found in user/system message text, or None."""
    if not blocked_topics:
        return None
    parts: list[str] = []
    for msg in messages:
        if msg.get("role") not in {"user", "system"}:
            continue
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
    haystack = " ".join(parts).lower()
    for topic in blocked_topics:
        needle = topic.strip().lower()
        if needle and needle in haystack:
            return topic
    return None


def extract_json_schema(response_format: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(response_format, dict):
        return None
    if response_format.get("type") != "json_schema":
        return None
    spec = response_format.get("json_schema")
    if isinstance(spec, dict) and isinstance(spec.get("schema"), dict):
        return spec["schema"]
    return None


def validate_json_content(content: str, schema: dict[str, Any]) -> str | None:
    """Return None if content is valid JSON matching schema, else an error message."""
    try:
        parsed = json.loads(content)
    except ValueError as exc:
        return f"Invalid JSON: {exc}"
    try:
        validate(instance=parsed, schema=schema)
    except ValidationError as exc:
        return f"Schema validation failed: {exc.message}"
    return None


def build_repair_messages(
    messages: list[dict[str, Any]],
    bad_content: str,
    error_message: str,
    schema: dict[str, Any],
) -> list[dict[str, Any]]:
    return [
        *messages,
        {"role": "assistant", "content": bad_content},
        {
            "role": "user",
            "content": (
                f"Your previous response failed JSON validation: {error_message}. "
                f"Return ONLY valid JSON matching this schema: {json.dumps(schema)}"
            ),
        },
    ]
