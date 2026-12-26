
import math

from config.llm_config import (
    LLM_CONTEXT_LENGTH,
)

from config.guardrail_config import (
    ESTIMATED_CHARS_PER_TOKEN,
    CONTEXT_SAFETY_MARGIN,
    MAX_QUESTION_CHARACTERS,
    MAX_EVIDENCE_ITEMS,
)


class ContextBudgetError(ValueError):

    pass


def estimate_tokens(text):

    if not isinstance(text, str):
        raise TypeError(
            "Text must be a string."
        )

    return math.ceil(
        len(text) / ESTIMATED_CHARS_PER_TOKEN
    )


def calculate_context_budget(
    system_prompt,
    user_prompt,
    output_tokens=256
):

    if (
        type(output_tokens) is not int
        or output_tokens <= 0
    ):

        raise ValueError(
            "Output tokens must be a positive integer."
        )

    estimated_input = (
        estimate_tokens(system_prompt)
        + estimate_tokens(user_prompt)
    )

    total_reserved = (
        estimated_input
        + output_tokens
        + CONTEXT_SAFETY_MARGIN
    )

    return {
        "context_length": LLM_CONTEXT_LENGTH,

        "estimated_input_tokens": estimated_input,

        "reserved_output_tokens": output_tokens,

        "safety_margin": CONTEXT_SAFETY_MARGIN,

        "total_reserved_tokens": total_reserved,

        "remaining_tokens": (
            LLM_CONTEXT_LENGTH - total_reserved
        ),

        "within_budget": (
            total_reserved <= LLM_CONTEXT_LENGTH
        ),

        "estimation_method": (
            "character_based_heuristic"
        )
    }


def validate_context_budget(
    system_prompt,
    user_prompt,
    output_tokens=256
):

    budget = calculate_context_budget(
        system_prompt,
        user_prompt,
        output_tokens
    )

    if not budget["within_budget"]:

        raise ContextBudgetError(
            "Estimated context budget exceeded."
        )

    return budget


def validate_question(question):

    if not isinstance(question, str):
        raise TypeError(
            "Question must be a string."
        )

    question = question.strip()

    if not question:

        raise ValueError(
            "Question cannot be empty."
        )

    if len(question) > MAX_QUESTION_CHARACTERS:

        raise ContextBudgetError(
            "Question exceeds the configured length limit."
        )

    return question


def validate_catalog_size(evidence_catalog):

    if len(evidence_catalog) > MAX_EVIDENCE_ITEMS:

        raise ContextBudgetError(
            "Evidence catalog exceeds the configured limit."
        )

    return evidence_catalog
