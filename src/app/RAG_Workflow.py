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

from app.clients import app_params, llm
from app.vector_store import get_retriever

langfuse = get_client()

system_prompt = langfuse.get_prompt(name="rag_app_system_prompt",
                                    type="text",
                                    label=app_params.prompt_label)

class RAGState(TypedDict):
    query:str
    retrieved_docs: list[Document]
    context:str
    prompt:ChatPromptTemplate
    response:str


def retrieve(state:RAGState) -> dict:
    query = state["query"]
    retriever = get_retriever()
    retrieved_docs = retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])
    return {"context":context,
            "retrieved_docs":retrieved_docs}


def augmentation(state:RAGState) -> dict:
    prompt = ChatPromptTemplate.from_messages([("system",system_prompt.prompt),
                                               ("human","context:{context}\n\n query:{query}")])

    return {"prompt":prompt}

def generation(state:RAGState) -> dict:
    query = state["query"]
    context = state["context"]
    prompt = state["prompt"]

    rag_chain = prompt | llm | StrOutputParser()
    response = rag_chain.invoke({"context":context, "query":query})

    return {"response":response}

# Build graph

graph_builder = StateGraph(RAGState)

graph_builder.add_node("retrieve",retrieve)
graph_builder.add_node("augmentation",augmentation)
graph_builder.add_node("generation",generation)

graph_builder.add_edge(START,"retrieve")
graph_builder.add_edge("retrieve","augmentation")
graph_builder.add_edge("augmentation","generation")
graph_builder.add_edge("generation",END)


graph = graph_builder.compile()
