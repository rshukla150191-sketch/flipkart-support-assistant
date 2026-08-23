"""
Part 3 Task 5 -- the LangGraph agent.

Nodes (4, satisfying the >=4 requirement):
  1. intent_node      - classifies policy / return_risk / product_image / blocked
  2. retrieval_node    - RAG retrieval over the policy knowledge base
  3. tool_node         - calls check_return_risk or classify_product_image
  4. response_node     - composes the final structured JSON via MOCK_LLM

Conditional edges: intent_node branches to retrieval_node, tool_node, or
straight to response_node (for a blocked/injected input) depending on intent.

Conversational state: `order_features` and `last_image_path` persist across
turns within one AgentSession so a follow-up like "what about that order?"
resolves against a previously mentioned order. A fresh AgentSession() starts
with that state empty/reset.
"""
import re

try:
    from langgraph.graph import StateGraph, END
except ImportError:
    from langgraph_shim import StateGraph, END

import guardrails
import mock_llm
from retriever import build_default_index
from tools import check_return_risk, classify_product_image

_INDEX, _DOCS, _CHUNKS = build_default_index()
_DOC_LOOKUP = {d["id"]: d for d in _DOCS}


# ---- Task 6 (routing side): deterministic, few-shot-grounded intent rules --

def classify_intent(text: str) -> str:
    t = text.lower()
    if re.search(r"\.(png|jpg|jpeg)\b", t) or "product photo" in t or "this image" in t or "classify" in t:
        return "product_image"
    if re.search(r"\border\b.*\b(return|risk|likely)\b", t) or "return risk" in t or "return probability" in t:
        return "return_risk"
    return "policy"


def _extract_order_features(text: str, remembered: dict) -> dict:
    """Toy slot-filling: pulls simple order-feature hints out of free text,
    falling back to whatever was remembered from earlier in the conversation."""
    features = dict(remembered) if remembered else {
        "price_inr": 1500, "discount_pct": 20, "customer_tenure_days": 200,
        "num_previous_orders": 3, "num_previous_returns": 0,
        "delivery_distance_km": 250, "delivery_days": 4, "is_weekend_order": 0,
        "rating_given": None, "product_category": "Apparel", "payment_method": "COD",
    }
    m = re.search(r"category[:\s]+(\w+)", text, re.IGNORECASE)
    if m:
        features["product_category"] = m.group(1).capitalize()
    m = re.search(r"(cod|prepaid_card|prepaid_upi|wallet)", text, re.IGNORECASE)
    if m:
        features["payment_method"] = m.group(1).upper() if m.group(1).lower() == "cod" else m.group(1)
    return features


def _extract_image_path(text: str, remembered: str):
    m = re.search(r"(\S+\.(?:png|jpg|jpeg))", text, re.IGNORECASE)
    return m.group(1) if m else remembered


# ---- graph nodes ------------------------------------------------------

def intent_node(state: dict) -> dict:
    guard = guardrails.check_prompt_injection(state["user_input"])
    if guard["blocked"]:
        state["intent"] = "blocked"
        state["guard_result"] = guard
        return state
    state["intent"] = classify_intent(state["user_input"])
    return state


def retrieval_node(state: dict) -> dict:
    results = _INDEX.search(state["user_input"], k=3)
    state["retrieved"] = results
    return state


def tool_node(state: dict) -> dict:
    if state["intent"] == "return_risk":
        features = _extract_order_features(state["user_input"], state.get("order_features"))
        state["order_features"] = features  # persisted across turns
        state["tool_result"] = check_return_risk(features)
    elif state["intent"] == "product_image":
        path = _extract_image_path(state["user_input"], state.get("last_image_path"))
        state["last_image_path"] = path
        state["tool_result"] = classify_product_image(path) if path else {"error": "no image path given"}
    return state


def response_node(state: dict) -> dict:
    if state["intent"] == "blocked":
        state["final_answer"] = mock_llm.compose_injection_block()
    elif state["intent"] == "policy":
        top = state.get("retrieved", [])
        top_score = top[0][1] if top else 0.0
        grounded = guardrails.check_groundedness(top_score)
        state["groundedness"] = grounded
        if not grounded["grounded"]:
            state["final_answer"] = mock_llm.compose_refusal(grounded["top_similarity"], grounded["threshold"])
        else:
            state["final_answer"] = mock_llm.compose_policy_answer(top)
    elif state["intent"] == "return_risk":
        state["final_answer"] = mock_llm.compose_return_risk_answer(state["tool_result"])
    elif state["intent"] == "product_image":
        state["final_answer"] = mock_llm.compose_image_answer(state["tool_result"])
    return state


def _route_from_intent(state: dict) -> str:
    return {
        "policy": "retrieval",
        "return_risk": "tool",
        "product_image": "tool",
        "blocked": "response",
    }[state["intent"]]


def build_graph():
    g = StateGraph(dict)
    g.add_node("intent", intent_node)
    g.add_node("retrieval", retrieval_node)
    g.add_node("tool", tool_node)
    g.add_node("response", response_node)
    g.set_entry_point("intent")
    g.add_conditional_edges("intent", _route_from_intent,
                             {"retrieval": "retrieval", "tool": "tool", "response": "response"})
    g.add_edge("retrieval", "response")
    g.add_edge("tool", "response")
    g.add_edge("response", END)
    return g.compile()


class AgentSession:
    """Wraps the compiled graph and carries conversational state across turns."""

    def __init__(self):
        self.app = build_graph()
        self.state = {}  # empty/reset for every fresh AgentSession()

    def ask(self, user_input: str) -> dict:
        turn_state = dict(self.state)
        turn_state["user_input"] = user_input
        result = self.app.invoke(turn_state)
        # persist only the cross-turn memory slots, not the whole per-turn state
        self.state = {
            "order_features": result.get("order_features"),
            "last_image_path": result.get("last_image_path"),
        }
        return result


if __name__ == "__main__":
    session = AgentSession()
    r1 = session.ask("How long can I return apparel?")
    print(r1["final_answer"])
