
import pytest

from domaintune.tools.finqa_interpreter import execute_program


def test_subtraction():
    assert execute_program("subtract(5829, 5735)") == pytest.approx(94)


def test_division():
    assert execute_program("divide(8.1, 56.0)") == pytest.approx(8.1 / 56.0)


def test_intermediate_reference():
    program = "subtract(153.7, 139.9), divide(#0, 139.9)"
    assert execute_program(program) == pytest.approx(13.8 / 139.9)


def test_multiple_intermediate_references():
    program = (
        "subtract(318.46, const_100), "
        "divide(#0, const_100), "
        "subtract(206.49, const_100), "
        "divide(#2, const_100), "
        "subtract(#1, #3)"
    )
    expected = (218.46 / 100) - (106.49 / 100)
    assert execute_program(program) == pytest.approx(expected)


def test_greater_true():
    assert execute_program("greater(286.61, 198.09)") == 1.0


def test_greater_false():
    assert execute_program("greater(281.09, 286.22)") == 0.0


def test_division_by_zero():
    with pytest.raises(ZeroDivisionError):
        execute_program("divide(10, 0)")


def test_invalid_reference():
    with pytest.raises(ValueError):
        execute_program("subtract(#0, 10)")


def test_unsupported_table_operation():
    with pytest.raises(NotImplementedError):
        execute_program("table_sum(1, 2)")


def test_empty_program():
    with pytest.raises(ValueError):
        execute_program("")
