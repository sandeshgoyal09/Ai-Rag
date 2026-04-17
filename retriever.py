import re
import operator
from typing import TypedDict, Annotated, Sequence
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage
import google.generativeai as genai
from tavily import TavilyClient
from config import Config
from prompts import Prompts
from embedding import get_single_embedding
from db import MongoVectorService
from logger import retriever_logger as logging

# Configure Services
genai.configure(api_key=Config.GOOGLE_API_KEY)
model = genai.GenerativeModel(Config.GEMINI_MODEL)
tavily_client = TavilyClient(api_key=Config.TAVILY_API_KEY)

prompts = Prompts()
mongo_db = MongoVectorService()


class AgentState(TypedDict):
    """
    State of the RAG agent
    """

    user_query: str
    old_context: str
    history: list
    current_context: str
    needs_retrieval: bool
    needs_fact_check: bool
    retrieval_query: str
    initial_answer: str
    fact_check_queries: list
    fact_check_results: str
    final_answer: str
    apply_fact_check: bool
    user_id: str
    messages: Annotated[Sequence[BaseMessage], operator.add]


# --- Nodes ---


def analyze_query(state: AgentState) -> AgentState:
    """Analyze query for retrieval necessity"""
    logging.info(f"Analyzing user query: {state['user_query'][:50]}...")
    response = model.generate_content(
        [
            prompts.analyze_user_query(
                state.get("old_context", ""),
                _format_history(state.get("history", [])),
                state["user_query"],
            )
        ]
    )

    text = response.text
    needs_retrieval = "yes" in _extract_field(text, "NEEDS_RETRIEVAL").lower()
    optimized_query = (
        _extract_field(text, "OPTIMIZED_QUERY")
        if needs_retrieval
        else state["user_query"]
    )

    state["needs_retrieval"] = needs_retrieval
    state["retrieval_query"] = optimized_query
    state["messages"] = [HumanMessage(content=f"Analyzing: {state['user_query']}")]
    return state


def retrieve_context(state: AgentState) -> AgentState:
    """Hybrid search with RRF"""
    logging.info(f"Retrieving context for: {state['retrieval_query'][:50]}...")

    top_k = Config.RETRIEVAL_TOP_K
    num_candidates = top_k * Config.CHUNK_MULTIPLIER

    # 1. Vector Search
    vector_results = mongo_db.similarity_search(
        get_single_embedding(state["retrieval_query"]),
        top_k=num_candidates,
        filter_query={"user_id": state["user_id"]},
    )

    # 2. BM25 Keyword Search
    keyword_results = mongo_db.keyword_search(
        query=state["retrieval_query"],
        top_k=num_candidates,
        filter_query={"user_id": state["user_id"]},
    )

    # 3. Reciprocal Rank Fusion (RRF)
    # RRF Score = 1 / (rank + k), where k is a constant usually set to 60
    k_rrf = Config.RRF_K
    rrf_scores = {}
    chunk_map = {}

    # Process vector results
    for rank, result in enumerate(vector_results, 1):
        chunk_id = result.get(
            "chunk_id", result.get("_id", result["text"][:50])
        )  # fallback ID
        rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (rank + k_rrf)
        chunk_map[chunk_id] = result

    # Process keyword results
    for rank, result in enumerate(keyword_results, 1):
        chunk_id = result.get("chunk_id", result.get("_id", result["text"][:50]))
        rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (rank + k_rrf)
        chunk_map[chunk_id] = result

    # Sort by RRF score descending
    sorted_chunks = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

    # Take top_k
    final_results = [chunk_map[chunk_id] for chunk_id in sorted_chunks[:top_k]]

    state["current_context"] = "\n\n".join([r["text"] for r in final_results])
    state["messages"].append(
        AIMessage(
            content=f"Retrieved {len(final_results)} chunks using Hybrid Search (RRF)"
        )
    )
    logging.info(f"Retrieved {len(final_results)} chunks using Hybrid Search (RRF)")
    return state


def generate_initial_answer(state: AgentState) -> AgentState:
    """Generate RAG answer"""
    logging.info("Generating initial answer from Gemini...")
    response = model.generate_content(
        [
            prompts.get_rag_prompt(
                state.get("old_context", ""),
                _format_history(state.get("history", [])),
                state.get("current_context", ""),
                state["user_query"],
            )
        ]
    )
    state["initial_answer"] = response.text
    state["messages"].append(AIMessage(content="Generated initial answer"))
    return state


def analyze_for_fact_check(state: AgentState) -> AgentState:
    """Determine fact check needs"""
    response = model.generate_content(
        [prompts.get_fact_check_prompt(state["initial_answer"], state["user_query"])]
    )
    text = response.text
    needs_check = "yes" in _extract_field(text, "NEEDS_FACT_CHECK").lower()

    queries = []
    if needs_check and "QUERIES:" in text:
        queries = [
            line.strip("- ").strip()
            for line in text.split("QUERIES:")[1].strip().split("\n")
            if line.strip().startswith("-")
        ]

    state["needs_fact_check"] = needs_check and state["apply_fact_check"]
    state["fact_check_queries"] = queries
    return state


def perform_fact_check(state: AgentState) -> AgentState:
    """Web search with Tavily"""
    logging.info(
        f"Performing fact check on {len(state['fact_check_queries'])} claims..."
    )
    results = []
    for q in state["fact_check_queries"]:
        try:
            search = tavily_client.search(q, max_results=2)
            results.append(
                f"\nQuery: {q}\n"
                + "\n".join(
                    [
                        f"- {r['title']}: {r['content']} ({r['url']})"
                        for r in search.get("results", [])
                    ]
                )
            )
        except Exception as e:
            results.append(f"Error searching {q}: {e}")

    state["fact_check_results"] = "\n".join(results)
    return state


def generate_final_answer(state: AgentState) -> AgentState:
    """Synthesize final answer"""
    logging.info("Synthesizing final answer...")
    if state.get("fact_check_results"):
        response = model.generate_content(
            [
                prompts.get_fact_verified_answer_prompt(
                    state["initial_answer"],
                    state["fact_check_results"],
                    state["user_query"],
                )
            ]
        )
        state["final_answer"] = response.text
    else:
        state["final_answer"] = state["initial_answer"]

    # Update history (keep last 3)
    history = state.get("history", [])
    history.append({"question": state["user_query"], "answer": state["final_answer"]})
    state["history"] = history[-3:]
    state["old_context"] = state.get(
        "current_context", ""
    )  # Keep context for next turn

    return state


# --- Helpers ---


def _format_history(history):
    return "\n".join([f"Q: {h['question']}\nA: {h['answer']}" for h in history])


def _extract_field(text: str, field: str) -> str:
    try:
        return text.split(f"{field}:")[1].split("\n")[0].strip()
    except IndexError:
        return ""


def replace_placeholders(text: str) -> str:
    """Replace <image_id> tags with base64"""
    pattern = r"<(table|picture|formula|image)_id>([a-f0-9\-]{36})</\1_id>"
    matches = list(re.finditer(pattern, text))
    if not matches:
        return text

    ids = list(set(m.group(2) for m in matches))
    images = mongo_db.get_images_by_ids(Config.IMAGE_COLLECTION, ids)

    def sub(m):
        return f"<base_64>{images.get(m.group(2), '')}</base_64>"

    return re.sub(pattern, sub, text)


# --- Workflow ---


def create_agent():
    workflow = StateGraph(AgentState)

    workflow.add_node("analyze", analyze_query)
    workflow.add_node("retrieve", retrieve_context)
    workflow.add_node("generate", generate_initial_answer)
    workflow.add_node("analyze_facts", analyze_for_fact_check)
    workflow.add_node("fact_check", perform_fact_check)
    workflow.add_node("finalize", generate_final_answer)

    workflow.set_entry_point("analyze")

    workflow.add_conditional_edges(
        "analyze",
        lambda s: "retrieve" if s["needs_retrieval"] else "generate",
        {"retrieve": "retrieve", "generate": "generate"},
    )
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", "analyze_facts")

    workflow.add_conditional_edges(
        "analyze_facts",
        lambda s: "fact_check" if s["needs_fact_check"] else "finalize",
        {"fact_check": "fact_check", "finalize": "finalize"},
    )
    workflow.add_edge("fact_check", "finalize")
    workflow.add_edge("finalize", END)

    return workflow.compile()


rag_app = create_agent()


def run_agent(query: str, user_id: str, history: list = None, context: str = ""):
    inputs = {
        "user_query": query,
        "history": history or [],
        "old_context": context,
        "needs_retrieval": False,
        "apply_fact_check": True,
        "user_id": user_id,
        "messages": [],
    }

    result = rag_app.invoke(inputs)

    final_text = replace_placeholders(result["final_answer"])
    return {
        "answer": final_text,
        "history": result["history"],
        "context": result["old_context"],
    }
