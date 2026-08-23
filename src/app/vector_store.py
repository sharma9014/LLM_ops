import hashlib

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor

from app.clients import logger, app_param, REPO_ROOT

PROCESSED_TRANSCRIPT_DIR = REPO_ROOT/ "data" / "processed"
VECTOR_STORE_DIR = REPO_ROOT / "saved-embeddings"

embedder = OpenAIEmbeddings(model=app_param.embedding_model,
                            dimensions=app_param.embedding_dimensions)

chunk_size = app_param.chunk_size
chunk_overlap = app_param.chunk_overlap

logger.info(f"Chunk_size: {chunk_size}")
logger.info(f"Chunk_overlap: {chunk_overlap}")
logger.info(f"Chunk_dimensions: {app_param.embedding_dimensions}")

vs = Chroma(collection_name=app_param.collection_name,
            embedding_function=embedder,
            persist_directory=VECTOR_STORE_DIR.as_posix())

def get_retriver():
    retriver = vs.as_retriever(search_type=app_param.search_type,
                               search_kwargs={"k":app_param.k})

    if app_param.contextual_compression:
        compression_llm = ChatOpenAI(model=app_param.compression_llm)
        compressor = LLMChainExtractor.llm_chain(compression_llm)

        compression_retriver = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=retriver
        )

        return compression_retriver
    return retriver

def chunk_hash(content:str) -> str:
    hashlib.sha256(content.encode("utf-8")).hexdigest()

def upsert_documents(chunk_size:int,
                     chunk_overlap:int) -> dict:
    chunker = RecursiveCharacterTextSplitter.from_tiktoken_encoder(app_param.tokenizer_encoding,
                                                                   encoding_name=app_param.tokenizer_encoding,
                                                                   chunk_size = chunk_size,
                                                                   chunk_overlap=chunk_overlap)
    files = sorted(PROCESSED_TRANSCRIPT_DIR.glob("*txt"))
    skipped_files:list[str] = []
    to_embed_chunks:list[Document] = []
    to_embed_ids:list[str] = []

    for file_path in files:

        try:
            text = file_path.read_text(encoding="utf-8")
        except OSError as e:
            logger.warning(f"Could not read {file_path.name}: {e}")
            skipped_files.append(file_path.name)
            continue

        document = Document(page_content=text,
                        metadata={"source":str(file_path)})

        file_chunks = chunker.split_documents([document])

        if not file_chunks:
            skipped_files.append(file_path.name)
            continue

        candidate_ids = [f"{file_path.name}::{i}" for i in range(len(file_chunks))]
        existing = vs.get(ids=candidate_ids, include=["metadatas"])
        existing_hash_by_id = {
            id_: (meta or {}).get("chunk_hash")
            for id_, meta in zip(existing["ids"], existing["metadatas"])
        }

        for chunk_id, chunk in zip(candidate_ids, file_chunks):
            new_hash = chunk_hash(chunk.page_content)
            if existing_hash_by_id.get(chunk_id) == new_hash:
                continue
            chunk.metadata["chunk_hash"] = new_hash
            to_embed_chunks.append(chunk)
            to_embed_ids.append(chunk_id)

    if to_embed_chunks:
        vs.add_documents(to_embed_chunks, ids=to_embed_ids)

    logger.info(
        f"Transcript upsert: scanned {len(files)} files, "
        f"embedded {len(to_embed_chunks)} new/changed chunks, "
        f"{len(skipped_files)} files unreadable/empty"
    )

    return {
        "files_scanned": len(files),
        "files_ingested": len(files) - len(skipped_files),
        "chunks_added": len(to_embed_chunks),
        "skipped_files": skipped_files,
    }


