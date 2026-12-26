
import json
import pytest

from backend.services.grounded_response_service import (
    build_evidence_prompt,
    render_grounded_response,
)


def test_evidence_prompt():

    prompt = build_evidence_prompt(
        "Why did GMV decline?",
        [
            {
                "evidence_id": "E001",
                "statement": "GMV declined."
            }
        ]
    )

    parsed = json.loads(prompt)

    assert parsed["question"] == (
        "Why did GMV decline?"
    )

    assert len(
        parsed["available_evidence"]
    ) == 1


def test_empty_question():

    with pytest.raises(ValueError):

        build_evidence_prompt(" ", [])


def test_render_verified_observation():

    response = render_grounded_response(
        analysis_date="2018-07-12",
        selected_evidence=[
            {
                "evidence_id": "E001",
                "category": "gmv",
                "statement": "GMV declined by 31.48%."
            }
        ],
        insufficient_evidence=False
    )

    assert "31.48%" in response

    assert "[E001]" in response


def test_render_insufficient_evidence():

    response = render_grounded_response(
        analysis_date="2018-07-12",
        selected_evidence=[],
        insufficient_evidence=True
    )

    assert "insufficient" in response


def test_render_causality_limitation():

    response = render_grounded_response(
        analysis_date="2018-07-12",
        selected_evidence=[],
        insufficient_evidence=True
    )

    assert (
        "do not establish causal relationships"
        in response
    )


def test_render_warning():

    response = render_grounded_response(
        analysis_date="2018-07-12",
        selected_evidence=[],
        insufficient_evidence=True,
        warnings=["Low sample size."]
    )

    assert "Low sample size." in response
