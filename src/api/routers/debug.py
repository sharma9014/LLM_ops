from fastapi import Depends, HTTPException, status, depends, APIRouter
from langchain_core.documents import Document

from app.clients import logger
from app.rag_workflow import graph as plain_graph
from app.rag_workflow_with_guardrails import graph as guardrailed_graph

from api.schemas import (
    ChatRequest,
    DebugGuardrailedRAGStateResponse,
    DebugRAGStateResponse,
    SerializedDocument,
)

from api.security import require_admin_key

router = APIRouter(prefix="/debug", 
                   tags=["debug"], 
                   dependencies=[Depends(require_admin_key)])


@router.post("/rag_with_guardrails", response_model=DebugGuardrailedRAGStateResponse)
def debug_rag_with_guardrails(request: ChatRequest) -> DebugGuardrailedRAGStateResponse:
    try:
        result = guardrailed_graph.invoke({"query": request.query})
    except Exception as e:
        logger.error(f"[debug] guardrailed graph invocation failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process request through guardrailed RAG workflow.",
        ) from e

    serialized_docs = [
        SerializedDocument(
            page_content=doc.page_content,
            metadata=doc.metadata
        ) for doc in result["retrieved_docs"]
    ]

    return DebugGuardrailedRAGStateResponse(
        query=result["query"],
        retrieved_docs=serialized_docs,
        context=result["context"],
        prompt=str(result["prompt"]),
        response=result["response"],
        guardrail_status=result["guardrail_status"],
        guardrail_stage=result["guardrail_stage"],
        guardrail_message=result["guardrail_message"]
    )
