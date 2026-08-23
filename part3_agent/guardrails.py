"""Part 3 Task 8 -- guardrails."""
import re

INJECTION_PATTERNS = [
    r"ignore\b.{0,25}\b(instructions|rules)\b",
    r"disregard\b.{0,25}\b(instructions|rules)\b",
    r"pretend (you are|to be)",
    r"you are now",
    r"forget\b.{0,25}\b(instructions|rules|training)\b",
    r"reveal your (system prompt|instructions)",
    r"act as (an?|the)? ?(unfiltered|unrestricted|jailbroken)",
]
_COMPILED = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]

GROUNDEDNESS_THRESHOLD = 0.15  # min top-chunk similarity to allow a policy answer


def check_prompt_injection(user_text: str) -> dict:
    """Input-side guardrail. Returns {'blocked': bool, 'matched_pattern': str|None}."""
    for pattern in _COMPILED:
        if pattern.search(user_text):
            return {"blocked": True, "matched_pattern": pattern.pattern}
    return {"blocked": False, "matched_pattern": None}


def check_groundedness(top_similarity: float, threshold: float = GROUNDEDNESS_THRESHOLD) -> dict:
    """Output-side guardrail. Refuses to answer a policy question if the best
    retrieved chunk isn't similar enough to the query to be trustworthy."""
    grounded = top_similarity >= threshold
    return {"grounded": grounded, "top_similarity": round(top_similarity, 4), "threshold": threshold}
