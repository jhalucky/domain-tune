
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


def test_table_operation_requires_table():
    with pytest.raises(ValueError, match="Table required"):
        execute_program("table_sum(1, 2)")


def test_empty_program():
    with pytest.raises(ValueError):
        execute_program("")


def test_numeric_constants():
    assert execute_program("divide(455, const_7)") == pytest.approx(455 / 7)


def test_large_constant():
    assert execute_program(
        "multiply(766801, const_1000000)"
    ) == pytest.approx(766801 * 1000000)


def test_percentage_operand():
    assert execute_program("divide(242, 9%)") == pytest.approx(242 / 0.09)


def test_decimal_percentage_operand():
    assert execute_program("multiply(100, 8.75%)") == pytest.approx(8.75)


def test_constant_in_multi_step_program():
    program = (
        "subtract(208.14, 100), "
        "divide(#0, 100), "
        "divide(const_1, const_5), "
        "exp(#1, #2), "
        "subtract(#3, const_1)"
    )

    expected = (1.0814 ** 0.2) - 1
    assert execute_program(program) == pytest.approx(expected)


def test_negative_constant():
    assert execute_program(
        "multiply(4.9, const_m1)"
    ) == pytest.approx(-4.9)

def test_table_average_integration():
    table = [
        ["", "2016", "2015", "2014"],
        ["operating income", "895.2", "808.4", "762.6"],
    ]

    result = execute_program(
        "table_average(operating income, none)",
        table=table,
    )

    assert result == pytest.approx(822.06667, abs=1e-4)


def test_table_sum_integration():
    table = [
        ["", "2011", "2010", "2009"],
        ["development costs", "1899", "2546", "2786"],
    ]

    result = execute_program(
        "table_sum(development costs, none)",
        table=table,
    )

    assert result == pytest.approx(7231)


def test_table_operation_without_table():
    with pytest.raises(ValueError):
        execute_program(
            "table_sum(development costs, none)"
        )


def test_table_operation_in_multi_step_program():
    table = [
        ["", "2008", "2009"],
        ["total", "100", "200"],
    ]

    program = "table_sum(total, none), divide(100, #0)"

    result = execute_program(program, table=table)

    assert result == pytest.approx(1 / 3)