import os

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://127.0.0.1:11434"
)

LLM_MODEL = os.getenv(
    "OPSIQ_LLM_MODEL",
    "qwen2.5:3b"
)

LLM_TEMPERATURE = 0.1

LLM_CONTEXT_LENGTH = 4096

LLM_MAX_TOKENS = 512

LLM_TIMEOUT_SECONDS = 180

LLM_CONNECT_TIMEOUT = 5

LLM_KEEP_ALIVE = "2m"

LLM_SEED = 42

DEFAULT_SYSTEM_PROMPT = """
You are OpsIQ, a business intelligence assistant.

Provide concise, accurate and evidence-based answers.

Do not invent business metrics, data or causal explanations.

Clearly acknowledge uncertainty and missing information.

Distinguish observed facts from recommendations.
""".strip()