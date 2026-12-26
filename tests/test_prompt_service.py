
import pytest

from backend.services.prompt_service import (
    list_available_tasks,
    get_system_prompt,
    build_messages,
    get_prompt_metadata,
)


def test_available_tasks():

    tasks = list_available_tasks()

    # assert len(tasks) == 9
    assert len(tasks) == 11
    assert "rag_evidence" in tasks
    assert "rag_review" in tasks

    assert "router" in tasks

    assert "grounded_rca" in tasks


@pytest.mark.parametrize(
    "task",
    list_available_tasks()
)
def test_supported_prompts(task):

    prompt = get_system_prompt(task)

    assert isinstance(prompt, str)

    assert "You are OpsIQ" in prompt

    assert "TASK-SPECIFIC INSTRUCTIONS" in prompt


def test_task_normalization():

    assert get_system_prompt(
        " ROUTER "
    ) == get_system_prompt("router")


def test_unknown_task():

    with pytest.raises(ValueError):

        get_system_prompt("unknown_task")


def test_invalid_task_type():

    with pytest.raises(TypeError):

        get_system_prompt(None)


def test_build_messages():

    messages = build_messages(
        "router",
        "Predict demand"
    )

    assert len(messages) == 2

    assert messages[0]["role"] == "system"

    assert messages[1]["role"] == "user"

    assert messages[1]["content"] == (
        "Predict demand"
    )


def test_empty_user_prompt():

    with pytest.raises(ValueError):

        build_messages("router", "   ")


def test_invalid_user_prompt():

    with pytest.raises(TypeError):

        build_messages("router", None)


def test_prompt_metadata():

    metadata = get_prompt_metadata(
        "router"
    )

    assert metadata["prompt_version"] == "2.2"

    assert metadata["task"] == "router"

    assert metadata[
        "system_prompt_characters"
    ] > 0
