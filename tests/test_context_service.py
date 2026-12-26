
import pytest

from backend.services.context_service import (
    estimate_tokens,
    calculate_context_budget,
    validate_context_budget,
    validate_question,
    validate_catalog_size,
    ContextBudgetError,
)


def test_token_estimation():

    assert estimate_tokens("abcdef") == 2


def test_empty_text():

    assert estimate_tokens("") == 0


def test_invalid_text():

    with pytest.raises(TypeError):

        estimate_tokens(None)


def test_valid_context_budget():

    result = calculate_context_budget(
        "System instructions",
        "User question"
    )

    assert result["within_budget"] is True


def test_context_overflow():

    with pytest.raises(ContextBudgetError):

        validate_context_budget(
            "System instructions",
            "x" * 20000
        )


def test_invalid_output_budget():

    with pytest.raises(ValueError):

        calculate_context_budget(
            "System",
            "Question",
            output_tokens=-1
        )


def test_valid_question():

    assert validate_question(
        "  Why did GMV decline?  "
    ) == "Why did GMV decline?"


def test_empty_question():

    with pytest.raises(ValueError):

        validate_question(" ")


def test_oversized_question():

    with pytest.raises(ContextBudgetError):

        validate_question("x" * 3000)


def test_oversized_catalog():

    with pytest.raises(ContextBudgetError):

        validate_catalog_size(
            [{}] * 21
        )
