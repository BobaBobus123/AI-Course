"""Structured intent contract for the language-model extraction step."""

from jsonschema import Draft202012Validator


INTENT_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {
            "type": "string",
            "enum": ["return", "cancel", "status", "other", "unknown"],
        },
        "order_id": {
            "anyOf": [
                {"type": "string", "minLength": 1, "maxLength": 32},
                {"type": "null"},
            ]
        },
        "item_query": {
            "anyOf": [
                {"type": "string", "minLength": 1, "maxLength": 120},
                {"type": "null"},
            ]
        },
        "reason": {
            "anyOf": [
                {
                    "type": "string",
                    "enum": [
                        "not_suitable",
                        "defect",
                        "wrong_item",
                        "damaged",
                        "unknown",
                    ],
                },
                {"type": "null"},
            ]
        },
        "quantity": {
            "anyOf": [
                {"type": "integer", "minimum": 1, "maximum": 1000},
                {"type": "null"},
            ]
        },
        "multiple_actions": {"type": "boolean"},
    },
    "required": [
        "intent",
        "order_id",
        "item_query",
        "reason",
        "quantity",
        "multiple_actions",
    ],
    "additionalProperties": False,
}

_VALIDATOR = Draft202012Validator(INTENT_SCHEMA)


class InvalidIntent(ValueError):
    """The model output did not satisfy the intent contract."""


def validate_intent(value: object) -> dict:
    errors = sorted(
        _VALIDATOR.iter_errors(value),
        key=lambda error: tuple(str(part) for part in error.absolute_path),
    )
    if errors:
        raise InvalidIntent(errors[0].message)
    return value
