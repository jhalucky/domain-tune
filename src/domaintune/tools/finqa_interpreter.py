
"""Safe interpreter for FinQA arithmetic programs."""

import math
import re
from domaintune.tools.table_operations import execute_table_operation


CONSTANTS = {
    "const_100": 100.0,
    "const_1000": 1000.0,
    "const_1": 1.0,
    "const_2": 2.0,
}



def _resolve_operand(token: str, results: list[float]) -> float:
    token = token.strip()

    # Intermediate result references: #0, #1, etc.
    if token.startswith("#"):
        reference = token[1:]

        if not reference.isdigit():
            raise ValueError(f"Invalid intermediate reference: {token}")

        index = int(reference)

        if index >= len(results):
            raise ValueError(f"Invalid intermediate reference: {token}")

        return results[index]

    # FinQA constants: const_1, const_100, const_1000000, etc.
    if token.startswith("const_"):
        constant = token.removeprefix("const_")

        # FinQA uses m to represent a negative constant.
        if constant.startswith("m"):
            constant = "-" + constant[1:]

        try:    
            value = float(constant)
        except ValueError as exc:
            raise ValueError(f"Invalid constant: {token}") from exc

    # Percentage literals: 9%, 8.75%, etc.
    elif token.endswith("%"):
        try:
            value = float(token[:-1]) / 100
        except ValueError as exc:
            raise ValueError(f"Invalid percentage: {token}") from exc

    # Ordinary numeric operands.
    else:
        try:
            value = float(token)
        except ValueError as exc:
            raise ValueError(f"Invalid operand: {token}") from exc

    if not math.isfinite(value):
        raise ValueError(f"Non-finite operand: {token}")

    return value



def _split_arguments(text: str) -> list[str]:
    """Split arguments while respecting nested parentheses."""
    arguments = []
    depth = 0
    start = 0

    for index, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("Unbalanced parentheses.")
        elif char == "," and depth == 0:
            arguments.append(text[start:index].strip())
            start = index + 1

    if depth != 0:
        raise ValueError("Unbalanced parentheses.")

    arguments.append(text[start:].strip())
    return arguments


def _execute_operation(name: str, args: list[float]):
    if name == "add" and len(args) == 2:
        return args[0] + args[1]

    if name == "subtract" and len(args) == 2:
        return args[0] - args[1]

    if name == "multiply" and len(args) == 2:
        return args[0] * args[1]

    if name == "divide" and len(args) == 2:
        if args[1] == 0:
            raise ZeroDivisionError("Division by zero.")
        return args[0] / args[1]

    if name == "greater" and len(args) == 2:
        return float(args[0] > args[1])

    if name == "exp" and len(args) == 2:
        return math.pow(args[0], args[1])

    raise ValueError(
        f"Unsupported operation or invalid argument count: {name}"
    )



def execute_program(
    program: str,
    table: list[list] | None = None,
) -> float:
    """Execute a sequential FinQA program with optional table operations."""

    if not isinstance(program, str) or not program.strip():
        raise ValueError("Program must be a non-empty string.")

    results = []
    operations = _split_arguments(program)

    for operation in operations:
        match = re.fullmatch(
            r"([a-zA-Z_][a-zA-Z0-9_]*)\((.*)\)",
            operation.strip(),
        )

        if not match:
            raise ValueError(f"Invalid operation syntax: {operation}")

        name, argument_text = match.groups()
        tokens = _split_arguments(argument_text)

        # Handle table operations.
        if name.startswith("table_"):
            if table is None:
                raise ValueError(
                    f"Table required for operation: {name}"
                )

            if len(tokens) != 2 or tokens[1].strip().lower() != "none":
                raise ValueError(
                    f"Unsupported table arguments: {argument_text}"
                )

            result = execute_table_operation(
                operation=name,
                label=tokens[0],
                table=table,
            )

        # Handle arithmetic and comparison operations.
        else:
            args = [
                _resolve_operand(token, results)
                for token in tokens
            ]

            result = _execute_operation(name, args)

        if not math.isfinite(result):
            raise ValueError("Operation produced a non-finite result.")

        results.append(result)

    if not results:
        raise ValueError("Program produced no results.")

    return results[-1]
