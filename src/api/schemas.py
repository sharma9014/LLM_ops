from typing import Literal
from pydantic import BaseModel,computed_field

class ChunkCountResponse(BaseModel):
    collection: str
    count: int

class TranscriptSyncResponse(BaseModel):
    files_scanned: int
    files_ingested: int
    chunks_Added: int
    skipped_files: list[str]

class AppHealthResponse(BaseModel):
    message: str

class DependencyHealthResponse(BaseModel):
    llm_health: Literal["healthy", "unhealthy"]
    llm_error: str | None = None
    retriever_health:Literal["healthy", "unhealthy"]
    retriever_error: str | None

    @computed_field
    @property
    def overall_health(self) -> Literal["healthy", "unhealthy"]:
        if self.retriever_health == "healthy" and self.llm_health == "healthy":
            return "healthy"
        else:
            return "unhealthy"

class ChatRequest(BaseModel):
    query:str

class UploadedFilesResponse(BaseModel):
    collection: str
    unique_files: int
    filenames: list[str]
