TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "apply_action",
        "description": "Apply one active-set action and return numerical KKT feedback.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["ADD", "DROP", "STOP"]},
                "index": {
                    "type": "integer",
                    "description": "Constraint index for ADD/DROP; -1 for STOP",
                },
            },
            "required": ["action", "index"],
            "additionalProperties": False,
        },
    },
}
