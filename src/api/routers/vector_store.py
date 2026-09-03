from fastapi import APIRouter, HTTPException, status, Depends

from app.clients import REPO_ROOT, logger
from app.vector_store import (
    PROCESSED_TRANSCRIPT_DIR,
    vs,
    app_params,
    chunk_size,
    chunk_overlap,
    upsert_documents
)

from utils.transcript_utils import load_and_clean_transcripts

from api.schemas import ChunkCountResponse, TranscriptSyncResponse
from api.security import required_admin_key


router = APIRouter(prefix="/internal/vector-store",
                   tags=["vector-store-admin"],
                   dependencies=[Depends(required_admin_key)])

RAW_TRANSCRIPTS_DIR = REPO_ROOT/ "data" / "raw"

@router.get("/chunks/count", response_model=ChunkCountResponse)
def count_chunk() -> ChunkCountResponse:
    try:
        count = vs._collection.count()
    except Exception as e:
        logger.error(f"[vector-store] failed to count chunks: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to count chunks in the vector store.",
        ) from e
    return ChunkCountResponse(collection=app_params.collection_name, count=count)

@router.get("/transcripts/sync",response_model=TranscriptSyncResponse)
def sync_transcripts() -> TranscriptSyncResponse:
    try:
        load_and_clean_transcripts(RAW_TRANSCRIPTS_DIR,PROCESSED_TRANSCRIPT_DIR)
        stats = upsert_documents(chunk_size=chunk_size,
                                 chunk_overlap=chunk_overlap)
    except Exception as e:
        logger.error(f"[vector-store] failed to sync transcripts: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to sync transcripts into the vector store.",
        ) from e

    return TranscriptSyncResponse(**stats)