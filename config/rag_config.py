
from config.settings import BASE_DIR


# Document configuration

DOCUMENTS_DIR = (
    BASE_DIR / "rag" / "documents"
)

SUPPORTED_DOCUMENT_EXTENSIONS = {
    ".md",
    ".txt"
}

MAX_DOCUMENT_BYTES = 1_000_000

DOCUMENT_SCHEMA_VERSION = "1.0"


# Chunking configuration

CHUNK_MAX_WORDS = 120

CHUNK_OVERLAP_WORDS = 20

CHUNK_SCHEMA_VERSION = "1.0"

CHUNKING_STRATEGY = "section_aware_word_overlap"


# Vector store configuration

VECTOR_STORE_SCHEMA_VERSION = "1.0"

VECTOR_INDEX_TYPE = "IndexFlatIP"

MAX_EMBEDDING_TOKENS = 256


# Retrieval configuration

DEFAULT_TOP_K = 5

MAX_TOP_K = 20

# Retrieval optimization

RETRIEVAL_MIN_SIMILARITY = 0.40

RETRIEVAL_CANDIDATE_K = 20

RETRIEVAL_DEFAULT_K = 5

RETRIEVAL_MAX_K = 20

RETRIEVAL_CATEGORIES = {
    "definitions",
    "policies",
    "methodology",
    "governance",
    "general"
}

RETRIEVAL_EVALUATION_K = (1, 3, 5, 10)

RETRIEVAL_EVALUATION_THRESHOLDS = (
    0.0,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6
)

# RAG answer generation

RAG_SCHEMA_VERSION = "1.0"

RAG_MAX_SOURCES = 3

RAG_MAX_QUESTION_CHARACTERS = 1000

RAG_MAX_OUTPUT_TOKENS = 256

RAG_MAX_ATTEMPTS = 2

RAG_INSUFFICIENT_ANSWER = (
    "The available OpsIQ knowledge base "
    "does not contain sufficient evidence "
    "to answer this question reliably."
)

RAG_ENABLE_SECONDARY_REVIEW = True

RAG_MAX_REVIEW_SOURCES = 5

RAG_REVIEW_OUTPUT_TOKENS = 64