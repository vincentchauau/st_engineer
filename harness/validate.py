"""Small JSON-schema-like validator for tool inputs and outputs.

Supports: type, required, properties, enum, minLength, maxLength, minimum,
maximum, items, additionalProperties: false.
"""

from __future__ import annotations

from typing import Any


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _type_matches(expected: str, actual: str) -> bool:
    if expected == "number":
        return actual in ("number", "integer")
    return expected == actual


def _enum_matches(value: Any, allowed: list[Any]) -> bool:
    # Python treats True == 1, so compare booleans with booleans explicitly.
    for option in allowed:
        if isinstance(value, bool) != isinstance(option, bool):
            continue
        if value == option:
            return True
    return False


def _check_scalar(schema: dict[str, Any], value: Any, path: str) -> list[str]:
    errors: list[str] = []
    if "enum" in schema and not _enum_matches(value, schema["enum"]):
        errors.append(f"{path} must be one of {', '.join(map(str, schema['enum']))}")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path} must be at least {schema['minLength']} characters")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path} must be at most {schema['maxLength']} characters")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path} must be >= {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path} must be <= {schema['maximum']}")
    return errors


def _check_object(schema: dict[str, Any], value: dict[str, Any], path: str) -> list[str]:
    errors: list[str] = []
    for key in schema.get("required", []):
        if key not in value:
            errors.append(f"{path}.{key} is required")
    properties = schema.get("properties", {})
    for key, child in properties.items():
        if key in value:
            errors.extend(_validate(child, value[key], f"{path}.{key}"))
    if schema.get("additionalProperties") is False:
        for key in value:
            if key not in properties:
                errors.append(f"{path}.{key} is not allowed")
    return errors


def _validate(schema: dict[str, Any], value: Any, path: str) -> list[str]:
    actual = _type_name(value)
    if "type" in schema and not _type_matches(schema["type"], actual):
        return [f"{path} must be of type {schema['type']}, got {actual}"]
    errors = _check_scalar(schema, value, path)
    if isinstance(value, dict):
        errors.extend(_check_object(schema, value, path))
    if isinstance(value, list):
        item_schema = schema.get("items", {})
        for index, item in enumerate(value):
            errors.extend(_validate(item_schema, item, f"{path}[{index}]"))
    return errors


def validate_against(schema: dict[str, Any], value: Any, root_name: str = "input") -> list[str]:
    """Return human-readable errors; an empty list means the value is valid."""
    return _validate(schema, value, root_name)
