"""A minimal JSON-schema subset (type, required, properties, enum, items) so the gateway needs no extra dependency."""
from __future__ import annotations

_TYPES = {"string": str, "number": (int, float), "integer": int, "boolean": bool, "array": list, "object": dict, "null": type(None)}


def validate(value, schema: dict, path: str = "$") -> str | None:
    """Return an error message, or None when ``value`` satisfies ``schema``."""
    t = schema.get("type")
    if t:
        py = _TYPES[t]
        ok = isinstance(value, py) and not (t in ("number", "integer") and isinstance(value, bool))
        if not ok:
            return f"{path}: expected {t}, got {type(value).__name__}"
    if "enum" in schema and value not in schema["enum"]:
        return f"{path}: {value!r} is not one of {schema['enum']}"
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                return f"{path}: missing required key {key!r}"
        for key, sub in schema.get("properties", {}).items():
            if key in value and (err := validate(value[key], sub, f"{path}.{key}")):
                return err
    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            if err := validate(item, schema["items"], f"{path}[{i}]"):
                return err
    return None
