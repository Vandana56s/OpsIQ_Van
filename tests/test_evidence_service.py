
import pytest

from backend.services.evidence_service import (
    create_evidence,
    format_percentage_change,
    validate_evidence_selection,
    EvidenceValidationError,
)


@pytest.fixture
def catalog():

    return [
        create_evidence(
            "E001",
            "orders",
            "Orders declined by 40%.",
            "test.orders"
        ),
        create_evidence(
            "E002",
            "gmv",
            "GMV declined by 30%.",
            "test.gmv"
        )
    ]


def test_create_evidence():

    record = create_evidence(
        "E001",
        "gmv",
        "GMV declined.",
        "test.gmv"
    )

    assert record["evidence_id"] == "E001"

    assert record["source"] == "test.gmv"


@pytest.mark.parametrize(
    "value, expected",
    [
        (25.123, "+25.12%"),
        (-31.478, "-31.48%"),
        (0, "+0.00%"),
        (None, "unavailable"),
        (float("nan"), "unavailable")
    ]
)
def test_percentage_format(value, expected):

    assert format_percentage_change(
        value
    ) == expected


def test_valid_evidence_selection(catalog):

    selected = validate_evidence_selection(
        ["E001"],
        catalog
    )

    assert len(selected) == 1

    assert selected[0]["category"] == "orders"


def test_unknown_evidence(catalog):

    with pytest.raises(EvidenceValidationError):

        validate_evidence_selection(
            ["E999"],
            catalog
        )


def test_duplicate_evidence(catalog):

    with pytest.raises(EvidenceValidationError):

        validate_evidence_selection(
            ["E001", "E001"],
            catalog
        )


def test_evidence_order_preserved(catalog):

    selected = validate_evidence_selection(
        ["E002", "E001"],
        catalog
    )

    assert selected[0]["evidence_id"] == "E002"


def test_empty_selection(catalog):

    assert validate_evidence_selection(
        [],
        catalog
    ) == []
