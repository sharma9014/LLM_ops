import hashlib

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from collections.abc import Sequence
from langchain_core.callbacks import Callbacks

from app.clients import logger, app_params, REPO_ROOT

PROCESSED_TRANSCRIPT_DIR = REPO_ROOT/ "data" / "processed"
VECTOR_STORE_DIR = REPO_ROOT / "saved-embeddings"

embedder = OpenAIEmbeddings(model=app_params.embedding_model,
                            dimensions=app_params.embedding_dimensions)

chunk_size = app_params.chunk_size
chunk_overlap = app_params.chunk_overlap

logger.info(f"Chunk_size: {chunk_size}")
logger.info(f"Chunk_overlap: {chunk_overlap}")
logger.info(f"Chunk_dimensions: {app_params.embedding_dimensions}")

vs = Chroma(collection_name=app_params.collection_name,
            embedding_function=embedder,
            persist_directory=VECTOR_STORE_DIR.as_posix())

# The stock LLMChainExtractor.compress_documents() calls the compression LLM
# once per retrieved chunk, one after another. batch() fans the same calls out
# across a thread pool (context and callbacks propagate), so retrieval waits
# for the slowest chunk instead of the sum of all of them.
# class ParallelLLMChainExtractor(LLMChainExtractor):

#     def compress_documents(
#         self,
#         documents: Sequence[Document],
#         query: str,
#         callbacks: Callbacks | None = None,
#     ) -> Sequence[Document]:
#         inputs = [self.get_input(query, doc) for doc in documents]
#         outputs = self.llm_chain.batch(inputs, config={"callbacks": callbacks})
#         return [
#             Document(page_content=output, metadata=doc.metadata)
#             for doc, output in zip(documents, outputs)
#             if output
#         ]


def get_retriever():
    # create the retriever
    retriever = vs.as_retriever(search_type=app_params.search_type,
                                search_kwargs={"k":app_params.k})

    if app_params.contextual_compression:
        # compressor
        compression_llm = ChatOpenAI(model=app_params.compression_llm)
        compressor = LLMChainExtractor.from_llm(compression_llm)

        # compression retriever
        compression_retriever = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=retriever
        )
        return compression_retriever

    return retriever

def chunk_hash(content:str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]

def upsert_documents(chunk_size:int,
                     chunk_overlap:int) -> dict:
    chunker = RecursiveCharacterTextSplitter.from_tiktoken_encoder(encoding_name=app_params.tokenizer_encoding,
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
            # print(f"New Hash: {new_hash}, Existing Hash: {existing_hash_by_id.get(chunk_id)}")
            if existing_hash_by_id.get(chunk_id) == new_hash:
                continue
            chunk.metadata["chunk_hash"] = new_hash
            to_embed_chunks.append(chunk)
            to_embed_ids.append(chunk_id)

    if to_embed_chunks:
        print("generating embeddings")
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