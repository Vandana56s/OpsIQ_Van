
from collections import Counter

from evaluation.runner import (
    load_benchmark,
)

from evaluation.unseen_evaluation import (
    load_unseen_benchmark,
    get_benchmark_hash,
)

from backend.services.prompt_service import (
    list_available_tasks,
)


def test_unseen_question_count():

    assert len(
        load_unseen_benchmark()
    ) == 24


def test_unique_question_ids():

    cases = load_unseen_benchmark()

    ids = [
        case["id"]
        for case in cases
    ]

    assert len(ids) == len(set(ids))


def test_category_balance():

    cases = load_unseen_benchmark()

    counts = Counter(
        case["category"]
        for case in cases
    )

    assert len(counts) == 6

    assert all(
        count == 4
        for count in counts.values()
    )


def test_no_development_id_overlap():

    development_ids = {
        case["id"]
        for case in load_benchmark()
    }

    unseen_ids = {
        case["id"]
        for case in load_unseen_benchmark()
    }

    assert development_ids.isdisjoint(
        unseen_ids
    )


def test_no_development_prompt_overlap():

    development_prompts = {
        case["prompt"].strip().lower()
        for case in load_benchmark()
    }

    unseen_prompts = {
        case["prompt"].strip().lower()
        for case in load_unseen_benchmark()
    }

    assert development_prompts.isdisjoint(
        unseen_prompts
    )


def test_supported_categories():

    available = set(
        list_available_tasks()
    )

    for case in load_unseen_benchmark():

        assert case["category"] in available


def test_required_fields():

    required = {
        "id",
        "category",
        "prompt",
        "evaluation_type",
        "expected"
    }

    for case in load_unseen_benchmark():

        assert required.issubset(case)


def test_benchmark_hash():

    fingerprint = get_benchmark_hash()

    assert len(fingerprint) == 64

    int(fingerprint, 16)


def test_hash_is_deterministic():

    assert (
        get_benchmark_hash()
        == get_benchmark_hash()
    )


def test_json_response_format():

    for case in load_unseen_benchmark():

        if case["evaluation_type"] == "json_exact":

            assert case["response_format"] == "json"
