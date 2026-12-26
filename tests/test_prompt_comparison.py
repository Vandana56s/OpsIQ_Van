
import pytest

from evaluation.prompt_comparison import (
    TaskPromptClient,
    classify_result_change,
    compare_question_results,
)

from backend.services.prompt_service import (
    get_system_prompt,
)


@pytest.mark.parametrize(
    "baseline, improved, expected",
    [
        (True, True, "stable_pass"),
        (False, True, "improvement"),
        (True, False, "regression"),
        (False, False, "persistent_failure")
    ]
)
def test_result_change(
    baseline,
    improved,
    expected
):

    assert classify_result_change(
        baseline,
        improved
    ) == expected


def make_result(
    question_id,
    passed,
    latency=100
):

    return {
        "id": question_id,
        "category": "numerical_reasoning",
        "passed": passed,
        "execution_time_ms": latency
    }


def test_question_comparison():

    baseline = [
        make_result("A", True),
        make_result("B", False)
    ]

    improved = [
        make_result("A", True),
        make_result("B", True)
    ]

    result = compare_question_results(
        baseline,
        improved
    )

    assert result["result_change"].tolist() == [
        "stable_pass",
        "improvement"
    ]


def test_latency_comparison():

    result = compare_question_results(
        [make_result("A", True, 100)],
        [make_result("A", True, 150)]
    )

    assert result.iloc[0][
        "latency_change_ms"
    ] == 50


def test_missing_question():

    with pytest.raises(ValueError):

        compare_question_results(
            [make_result("A", True)],
            [make_result("B", True)]
        )


def test_duplicate_questions():

    with pytest.raises(ValueError):

        compare_question_results(
            [
                make_result("A", True),
                make_result("A", True)
            ],
            [make_result("A", True)]
        )


class MockClient:

    model = "test-model"

    def generate(self, **kwargs):

        return kwargs


def test_prompt_adapter():

    adapter = TaskPromptClient(
        client=MockClient(),
        task="numerical_reasoning"
    )

    result = adapter.generate(
        prompt="Calculate 5 + 5",
        temperature=0.1,
        max_tokens=256
    )

    assert result["system_prompt"] == (
        get_system_prompt(
            "numerical_reasoning"
        )
    )

    assert result["temperature"] == 0.1

    assert result["max_tokens"] == 256


def test_adapter_model_preserved():

    adapter = TaskPromptClient(
        client=MockClient(),
        task="numerical_reasoning"
    )

    assert adapter.model == "test-model"
