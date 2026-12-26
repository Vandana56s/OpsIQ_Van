import json
from backend.services.reliability_service import (
    select_evidence_reliably,
)

from backend.services.context_service import (
    validate_question,
)
from backend.services.unified_rca import (
    get_rca_tool_response,
)

from backend.services.evidence_service import (
    build_evidence_catalog,
    validate_evidence_selection,
    EvidenceValidationError,
)

from backend.services.structured_llm_service import (
    generate_structured,
)

from backend.schemas.llm_schemas import (
    EvidenceSelectionResponse,
)

def build_evidence_prompt(
    question,
    evidence_catalog
):

    if not isinstance(question, str):
        raise TypeError(
            "Question must be a string."
        )

    if not question.strip():
        raise ValueError(
            "Question cannot be empty."
        )

    payload = {
        "question": question.strip(),
        "available_evidence": evidence_catalog
    }

    return json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
        allow_nan=False
    )


def select_relevant_evidence(
    question,
    evidence_catalog,
    client=None
):

    prompt = build_evidence_prompt(
        question,
        evidence_catalog
    )

    result = generate_structured(
        prompt=prompt,
        task="evidence_selection",
        response_model=EvidenceSelectionResponse,
        client=client,
        temperature=0.1,
        max_tokens=256
    )

    data = result["data"]

    selected = validate_evidence_selection(
        data["evidence_ids"],
        evidence_catalog
    )

    insufficient = data[
        "insufficient_evidence"
    ]

    if not selected and not insufficient:

        raise EvidenceValidationError(
            "No evidence selected despite "
            "claiming sufficient evidence."
        )

    return {
        "selected_evidence": selected,
        "insufficient_evidence": insufficient,
        "model": result["model"],
        "metrics": result["metrics"],
        "prompt_metadata": result[
            "prompt_metadata"
        ]
    }

def render_grounded_response(
    analysis_date,
    selected_evidence,
    insufficient_evidence,
    warnings=None
):

    lines = [
        f"Historical business analysis: {analysis_date}",
        ""
    ]

    if insufficient_evidence:

        lines.append(
            "The available evidence is insufficient "
            "to fully answer the question."
        )

        lines.append("")

    observations = [
        item for item in selected_evidence
        if item["category"] != "recommendation"
    ]

    recommendations = [
        item for item in selected_evidence
        if item["category"] == "recommendation"
    ]

    if observations:

        lines.append("Verified observations:")

        for item in observations:

            lines.append(
                f"- {item['statement']} "
                f"[{item['evidence_id']}]"
            )

    if recommendations:

        lines.append("")
        lines.append("Suggested actions:")

        for item in recommendations:

            lines.append(
                f"- {item['statement']} "
                f"[{item['evidence_id']}]"
            )

        lines.append(
            "Recommendations require human review."
        )

    lines.append("")
    lines.append("Limitations:")

    lines.append(
        "- This analysis uses historical business data."
    )

    lines.append(
        "- Measured contributions do not establish "
        "causal relationships."
    )

    for warning in warnings or []:

        if isinstance(warning, str):

            lines.append(f"- {warning}")

    return "\n".join(lines)


def generate_grounded_business_response(
    question,
    target_date,
    client=None
):

    question = validate_question(question)
    rca = get_rca_tool_response(
        target_date
    )

    evidence_catalog = (
        build_evidence_catalog(rca)
    )

    selection = select_evidence_reliably(
    question=question,
    evidence_catalog=evidence_catalog,
    client=client
    )

    warnings = rca.get(
        "reliability",
        {}
    ).get(
        "warnings",
        []
    )
    warnings = list(warnings)
    if selection["fallback_used"]:
        warnings.append(
        "Evidence was selected using deterministic "
        "rules instead of validated LLM selection. "
        "The response may be less comprehensive."
        )

    response = render_grounded_response(
        analysis_date=rca["analysis_date"],
        selected_evidence=selection[
            "selected_evidence"
        ],
        insufficient_evidence=selection[
            "insufficient_evidence"
        ],
        warnings=warnings
    )

    return {
        "status": "success",
        "question": question,
        "analysis_date": rca["analysis_date"],
        "historical_demo": True,
        "answer": response,

        "evidence_count": len(
            evidence_catalog
        ),

        "selected_evidence_count": len(
            selection["selected_evidence"]
        ),

        "selected_evidence": selection[
            "selected_evidence"
        ],

        "insufficient_evidence": selection[
            "insufficient_evidence"
        ],

        "model": selection["model"],

        "prompt_metadata": selection[
            "prompt_metadata"
        ],

        "llm_metrics": selection["metrics"],

        "grounding_method": (
            selection["selection_method"]
              + "_and_deterministic_rendering"
              ),

        "causal_relationship_confirmed": False,

        "selection_method": selection[
    "selection_method"
],

"fallback_used": selection[
    "fallback_used"
],

"attempt_count": selection[
    "attempt_count"
],

"attempts": selection[
    "attempts"
],

"total_selection_time_ms": selection[
    "total_selection_time_ms"
]
    }
