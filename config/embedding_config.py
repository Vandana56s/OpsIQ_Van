from config.settings import BASE_DIR


EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

EMBEDDING_DIMENSION = 384

EMBEDDING_BATCH_SIZE = 16

EMBEDDING_THREADS = 2

EMBEDDING_CACHE_DIR = (
    BASE_DIR
    / "artifacts"
    / "models"
    / "embeddings"
)

VECTOR_STORE_DIR = (
    BASE_DIR
    / "artifacts"
    / "vector_store"
)