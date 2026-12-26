
from pydantic import BaseModel, ConfigDict, Field


class KnowledgeDocument(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True
    )

    document_id: str = Field(min_length=1)

    title: str = Field(min_length=1)

    category: str = Field(min_length=1)

    source_path: str = Field(min_length=1)

    content: str = Field(min_length=1)

    content_hash: str = Field(
        min_length=64,
        max_length=64
    )

    character_count: int = Field(gt=0)

    schema_version: str = "1.0"


class DocumentChunk(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True
    )

    chunk_id: str = Field(min_length=1)

    document_id: str = Field(min_length=1)

    document_title: str = Field(min_length=1)

    category: str = Field(min_length=1)

    source_path: str = Field(min_length=1)

    document_hash: str = Field(
        min_length=64,
        max_length=64
    )

    section_title: str = Field(min_length=1)

    section_index: int = Field(ge=0)

    chunk_index: int = Field(ge=0)

    content: str = Field(min_length=1)

    embedding_text: str = Field(min_length=1)

    word_count: int = Field(gt=0)

    schema_version: str = "1.0"
