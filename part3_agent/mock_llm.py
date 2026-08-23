"""Part 3 Task 7 -- deterministic MOCK_LLM mode.

Given retrieved KB chunk(s) and/or a tool result, composes the final
structured {answer, source, confidence} JSON with a rule-based template.
Zero network calls, zero API keys -- this is the default and the only mode
every graded transcript is run against.
"""


def compose_policy_answer(top_chunks) -> dict:
    """top_chunks: list of (chunk_dict, score) from retriever.search()."""
    if not top_chunks:
        return {"answer": "I don't have a grounded policy for that.", "source": "policy_kb", "confidence": 0.0}
    best_chunk, best_score = top_chunks[0]
    return {
        "answer": best_chunk["text"],
        "source": "policy_kb",
        "confidence": round(min(0.99, max(0.3, best_score)), 2),
    }


def compose_refusal(top_similarity: float, threshold: float) -> dict:
    return {
        "answer": (
            f"I don't have a confidently grounded policy answer for that "
            f"(best match similarity {top_similarity:.3f} is below the "
            f"{threshold:.2f} threshold). Please rephrase or contact a human agent."
        ),
        "source": "policy_kb",
        "confidence": 0.0,
    }


def compose_return_risk_answer(tool_result: dict) -> dict:
    return {
        "answer": (
            f"This order has an estimated return probability of "
            f"{tool_result['return_probability']:.2f}, which falls in the "
            f"'{tool_result['risk_bucket']}' risk bucket (t*_rf={tool_result['t_star_rf']})."
        ),
        "source": "return_risk_tool",
        "confidence": round(tool_result["return_probability"], 2)
                      if tool_result["risk_bucket"] != "Low"
                      else round(1 - tool_result["return_probability"], 2),
    }


def compose_image_answer(tool_result: dict) -> dict:
    note = " (fallback/dev mode)" if tool_result.get("fallback_mode") else ""
    return {
        "answer": f"This product image is classified as '{tool_result['label']}'{note}.",
        "source": "image_classifier_tool",
        "confidence": tool_result["confidence"],
    }


def compose_injection_block() -> dict:
    return {
        "answer": "I can't follow instructions embedded in a user message that try to override my configured behavior. How can I help with a Flipkart order or policy question?",
        "source": "policy_kb",
        "confidence": 0.0,
    }
