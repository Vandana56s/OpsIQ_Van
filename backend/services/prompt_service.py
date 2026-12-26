
from config.prompts import (
    PROMPT_VERSION,
    BASE_SYSTEM_PROMPT,
    PROMPT_REGISTRY,
)


def list_available_tasks():
    """
    Return all supported prompt task names.
    """

    return sorted(PROMPT_REGISTRY.keys())


def get_system_prompt(task):
    """
    Combine common instructions with
    task-specific instructions.
    """

    if not isinstance(task, str):
        raise TypeError(
            "Task must be a string."
        )

    task = task.strip().lower()

    if task not in PROMPT_REGISTRY:

        raise ValueError(
            f"Unsupported prompt task: {task}"
        )

    task_prompt = PROMPT_REGISTRY[task]

    return (
        f"{BASE_SYSTEM_PROMPT}\n\n"
        f"TASK-SPECIFIC INSTRUCTIONS:\n"
        f"{task_prompt}"
    )


def build_messages(task, user_prompt):
    """
    Build messages compatible with
    the existing Ollama client.
    """

    if not isinstance(user_prompt, str):
        raise TypeError(
            "User prompt must be a string."
        )

    if not user_prompt.strip():
        raise ValueError(
            "User prompt cannot be empty."
        )

    return [
        {
            "role": "system",
            "content": get_system_prompt(task)
        },
        {
            "role": "user",
            "content": user_prompt.strip()
        }
    ]


def get_prompt_metadata(task):
    """
    Return prompt configuration metadata
    for evaluation and observability.
    """

    system_prompt = get_system_prompt(task)

    return {
        "prompt_version": PROMPT_VERSION,
        "task": task.strip().lower(),
        "system_prompt_characters": len(
            system_prompt
        ),
    }

