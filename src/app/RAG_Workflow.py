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

#load document directory

ROOT_DIR = Path(__file__).parent.parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
VECTOR_STORE = ROOT_DIR / "saved-embeddings"

#load model
chat_model = ChatOpenAI(model="gemini-3.5-flash",
                        openai_api_key = os.getenv("OPENROUTER_API_KEY"),
                        openai_api_base="https://openrouter.ai/api/v1")

#embedder
embedder = OpenAIEmbeddings(model="text-embedding-3-small",
                            api_key=os.getenv("OPENROUTER_API_KEY"),
                            base_url="https://openrouter.ai/api/v1",
                            dimensions=1536)

chunk_size = 300
chunk_overlap = 30

def upsert_document(chunk_size:int,chunk_overlap:int):
    #directory loader

    loader = DirectoryLoader(path=PROCESSED_DIR.as_posix(),
                             loader_cls=TextLoader,
                             show_progress=True)
    #load the docs
    docs = loader.load()

    # chunking
    chunker = RecursiveCharacterTextSplitter.from_tiktoken_encoder(encoding_name="o200k_base",
                                                                  chunk_size=chunk_size,
                                                                  chunk_overlap=chunk_overlap)
    chunks = chunker.split_documents(docs)

    #Vector store
    vector = Chroma(collection_name="rag_demo",
                    embedding_function=embedder,
                    persist_directory=VECTOR_STORE.as_posix())
    
    vector.add_documents(chunks)

    return vector

def load_Knowledge_Base():
    vs = Chroma(collection_name="rag_demo",
                embedding_function=embedder,
                persist_directory=VECTOR_STORE.as_posix())
    return vs

if VECTOR_STORE.exists():
    vs = load_Knowledge_Base()
else:
    vs = upsert_document(chunk_size=chunk_size,chunk_overlap=chunk_overlap)

retriver = vs.as_retriever(search_type="similarity",
                           search_kwargs={"k":3})


class RAGState(TypedDict):
    query:str
    retrived_docs: list[Document]
    context:str
    prompt:ChatPromptTemplate
    response:str


def retrive(state:RAGState) -> dict:
    print("retriving docs")
    query = state["query"]
    retrived_docs = retriver.invoke(query)

    context = "\n\n".join([doc.page_content for doc in retrived_docs])
    return {"context":context,
            "retrived_docs":retrived_docs}

system_prompt = """You are a helpful assistant. Answer the user query
based on the given context only. If you do not know the answer
say I don't know. Do not add any preamble to the response.
Always try to answer in simple language. make sure your answer sticks to the input and the available context,
and be factually correct"""

def augmentation(state:RAGState) -> dict:
    prompt = ChatPromptTemplate.from_messages([("system",system_prompt),
                                               ("human","context:{context}\n\n query:{query}")])

    return {"prompt":prompt}

def generation(state:RAGState) -> dict:
    query = state["userQuery"]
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
