import asyncio
from typing import TypedDict, Literal
from guardrails.errors import ValidationError

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langgraph.graph import StateGraph, START, END
from app.guardrails import validate_input, validate_output, validate_retrieval
from app.clients import logger, llm, app_param
from app.vector_store import get_retriver

from langfuse import get_client

langfuse = get_client()

system_prompt = langfuse.get_prompt(name="rag_app_system_prompt",
                             type="text",
                             label=app_param.prompt_label)

CRITICAL_FALLBACK_MESSAGE = (
    "Something went wrong while processing your request and it could not be "
    "completed safely. Please try again in a moment."
)
SOFT_FALLBACK_MESSAGE = (
    "I couldn't produce a fully reliable answer to that question. Could you "
    "rephrase it or ask something more specific?"
)

class GuardrailRAGState(TypedDict):
    query:str
    context:str
    retrieved_docs:list[Document]
    response:str
    guardrail_status: Literal["ok", "exception", "refrain"]
    guardrail_stage: Literal["input", "retrieval", "output"]
    guardrail_message: str

def retrieve(state:GuardrailRAGState) -> dict:
    query = state["query"]
    retrieved_docs = get_retriver().invoke(query)

    context = "\n\n".join([chunk.page_content for chunk in retrieved_docs])

    return {"context": context,
            "retrieved_docs":retrieved_docs}

def augment(state:GuardrailRAGState) -> dict:
    prompt = ChatPromptTemplate.from_message([
        ("system",system_prompt.prompt),
        ("user", "context: {context} \n\n query:{query}")
    ])

    return {"prompt":prompt}

def generation(state:GuardrailRAGState) -> dict:
    query = state["query"]
    context = state["context"]
    prompt = state["prompt"]

    chain = prompt | llm | StrOutputParser()

    response = chain.invoke({"context":context,"query":query})

    return {"response":response}

def input_guardrails_node(state:GuardrailRAGState) -> dict:
    try:
        query = state["query"]
        outcome = asyncio.run(validate_input(query))

    except ValidationError as e:
        return {
            "guardrail_status":"exception",
            "guardrail_stage" : "input",
            "guardrail_message": str(e)
        }

    if not outcome.validation_passed:

        return {
            "guardrail_status":"refrain",
            "guardrail_stage" : "input",
            "guardrail_message": outcome.error or "Input failed validation.",
        }

    return {
         "query": outcome.validated_output or query,
         "guardrail_status":"ok",
         "guardrail_stage" : "input",
         "guardrail_message": ""
    }

def retrieval_guardrails_node(state:GuardrailRAGState) -> dict:
    try:
        context = state["context"]
        outcome = asyncio.run(validate_retrieval(context))

    except ValidationError as e:
        return {
            "guardrail_status":"exception",
            "guardrail_stage" : "retrieval",
            "guardrail_message": str(e)
        }

    if not outcome.validation_passed:

        return {
            "guardrail_status":"refrain",
            "guardrail_stage" : "retrieval",
            "guardrail_message": outcome.error or "Retrieval failed validation.",
        }

    return {
         "guardrail_status":"ok",
         "guardrail_stage" : "retrieval",
         "guardrail_message": ""
    }

def output_guardrails_node(state:GuardrailRAGState) -> dict:
    try:
        docs = [doc.page_content for doc in state["retrieved_docs"]]
        query = state["query"]
        response = state["response"]
        outcome = asyncio.run(validate_output(query=query,
                                              response=response,
                                              sources=docs))

    except ValidationError as e:
        return {
            "guardrail_status":"exception",
            "guardrail_stage" : "output",
            "guardrail_message": str(e)
        }

    if not outcome.validation_passed:

        return {
            "guardrail_status":"refrain",
            "guardrail_stage" : "output",
            "guardrail_message": outcome.error or "Output failed validation.",
        }

    return {
         "guardrail_status":"ok",
         "guardrail_stage" : "output",
         "guardrail_message": ""
    }

def guardrail_router(state:GuardrailRAGState) -> str:
    return state["guardrail_status"]

def error_fallback_node(state: GuardrailRAGState) -> dict:
    logger.error(
        f"[error_fallback] stage={state.get('guardrail_stage')} "
        f"message={state.get('guardrail_message')}"
    )
    return {
        "response": CRITICAL_FALLBACK_MESSAGE,
        "retrieved_docs": state.get("retrieved_docs", []),
    }


def soft_fallback_node(state: GuardrailRAGState) -> dict:
    logger.warning(
        f"[soft_fallback] stage={state.get('guardrail_stage')} "
        f"message={state.get('guardrail_message')}"
    )
    return {
        "response": SOFT_FALLBACK_MESSAGE,
        "retrieved_docs": state.get("retrieved_docs", []),
    }

# build graph

graph_builder = StateGraph(GuardrailRAGState)

graph_builder.add_node("input_guardrail", input_guardrails_node)
graph_builder.add_node("retrieve", retrieve)
graph_builder.add_node("retrieve_guardrail", retrieval_guardrails_node)
graph_builder.add_node("augment", augment)
graph_builder.add_node("generation", generation)
graph_builder.add_node("output_guardrail", output_guardrails_node)
graph_builder.add_node("error_fallback", error_fallback_node)
graph_builder.add_node("soft_fallback", soft_fallback_node)

graph_builder.add_edge(START,"input_guardrail")

graph_builder.add_conditional_edges(
    "input_guardrail",
    guardrail_router,
    {"ok":"retrieve", "exception":"error_fallback", "refrain":"soft_fallback"})

graph_builder.add_edge("retrieve","retrieve_guardrail")


graph_builder.add_conditional_edges(
    "retrieve_guardrail",
    guardrail_router,
    {"ok":"augment", "exception":"error_fallback", "refrain":"soft_fallback"})

graph_builder.add_edge("augment","generation")
graph_builder.add_edge("generation","output_guardrail")


graph_builder.add_conditional_edges(
    "output_guardrail",
    guardrail_router,
    {"ok":END, "exception":"error_fallback", "refrain":"soft_fallback"})


graph_builder.add_edge("error_fallback",END)
graph_builder.add_edge("soft_fallback",END)

graph = graph_builder.compile()



