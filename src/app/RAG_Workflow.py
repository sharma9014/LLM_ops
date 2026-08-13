from langchain_community.document_loaders import TextLoader,DirectoryLoader
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from pathlib import Path
from langgraph.graph import StateGraph, START, END
import os
from typing import TypedDict
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langfuse import get_client
from config.config_validator import param_config
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor

app_params = param_config.rag_app

load_dotenv()

#load document directory

ROOT_DIR = Path(__file__).parent.parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
VECTOR_STORE = ROOT_DIR / "saved-embeddings"

#load model
chat_model = ChatOpenAI(model=app_params.llm)

#embedder
embedder = OpenAIEmbeddings(model=app_params.embedding_model,
                            dimensions=app_params.embedding_dimensions)

chunk_size = app_params.chunk_size
chunk_overlap = app_params.chunk_overlap

langfuse = get_client()

system_prompt = langfuse.get_prompt(name="rag_app_system_prompt",
                                    type="text",
                                    label=app_params.prompt_label)

def upsert_document(chunk_size:int,chunk_overlap:int):
    #directory loader

    loader = DirectoryLoader(path=PROCESSED_DIR.as_posix(),
                             loader_cls=TextLoader,
                             show_progress=True)
    #load the docs
    docs = loader.load()

    # chunking
    chunker = RecursiveCharacterTextSplitter.from_tiktoken_encoder(encoding_name=app_params.tokenizer_encoding,
                                                                  chunk_size=chunk_size,
                                                                  chunk_overlap=chunk_overlap)
    chunks = chunker.split_documents(docs)

    #Vector store
    vector = Chroma(collection_name=app_params.collection_name,
                    embedding_function=embedder,
                    persist_directory=VECTOR_STORE.as_posix())
    
    vector.add_documents(chunks)

    return vector

def load_Knowledge_Base():
    vs = Chroma(collection_name=app_params.collection_name,
                embedding_function=embedder,
                persist_directory=VECTOR_STORE.as_posix())
    return vs

if VECTOR_STORE.exists():
    vs = load_Knowledge_Base()
else:
    vs = upsert_document(chunk_size=chunk_size,chunk_overlap=chunk_overlap)

def get_retriever():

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


class RAGState(TypedDict):
    query:str
    retrived_docs: list[Document]
    context:str
    prompt:ChatPromptTemplate
    response:str


def retrive(state:RAGState) -> dict:
    query = state["query"]
    retrived_docs = get_retriever().invoke(query)
    context = "\n\n".join([doc.page_content for doc in retrived_docs])
    return {"context":context,
            "retrived_docs":retrived_docs}


def augmentation(state:RAGState) -> dict:
    prompt = ChatPromptTemplate.from_messages([("system",system_prompt.prompt),
                                               ("human","context:{context}\n\n query:{query}")])

    return {"prompt":prompt}

def generation(state:RAGState) -> dict:
    query = state["query"]
    context = state["context"]
    prompt = state["prompt"]

    rag_chain = prompt | chat_model | StrOutputParser()
    response = rag_chain.invoke({"context":context, "query":query})

    return {"response":response}

# Build graph

graph_builder = StateGraph(RAGState)

graph_builder.add_node("retrive",retrive)
graph_builder.add_node("augmentation",augmentation)
graph_builder.add_node("generation",generation)

graph_builder.add_edge(START,"retrive")
graph_builder.add_edge("retrive","augmentation")
graph_builder.add_edge("augmentation","generation")
graph_builder.add_edge("generation",END)


graph = graph_builder.compile()
