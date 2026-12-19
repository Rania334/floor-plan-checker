"""The agentic pipeline as a LangGraph graph:

    extract -> verify --ok--------------------------> rules -> END
                  \\--problems, attempts left--> extract (with the problems as feedback)
                  \\--problems, no attempts left--> flag -> rules -> END   (marked for a human)

The model never decides whether its own answer is good: the geometry does. A drawing whose
extraction still fails verification after the retry is FLAGGED, not passed, because a wrong
"pass" on a spec check is the expensive mistake.
"""
from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from PIL import Image

from plancheck.extract import extract, to_json
from plancheck.rules import check_all
from plancheck.verify import to_planmodel, verify


class State(TypedDict, total=False):
    image: str
    model: str
    effort: str
    max_attempts: int
    extraction: Any           # Extraction | None (latest)
    issues: list[str]
    attempts: list[dict]      # per call: extraction json, issues, usage, error
    status: str               # verified | flagged | error
    rules: dict


def node_extract(s: State) -> State:
    prev = s.get("extraction")
    r = extract(s["image"], s["model"], s.get("effort", "medium"),
                previous=prev if s.get("issues") else None, issues=s.get("issues"))
    attempts = list(s.get("attempts", [])) + [{"extraction": to_json(r["extraction"]), "usage": r["usage"],
                                               "error": r["error"], "issues": None}]
    out: State = {"attempts": attempts}
    if r["extraction"] is not None:
        out["extraction"] = r["extraction"]
    elif prev is None:
        out["status"] = "error"
    return out


def node_verify(s: State) -> State:
    issues = verify(s["extraction"], Image.open(s["image"]).size)
    attempts = list(s["attempts"])
    attempts[-1] = {**attempts[-1], "issues": issues}
    return {"issues": issues, "attempts": attempts}


def route_after_extract(s: State) -> str:
    return "end" if s.get("status") == "error" else "verify"


def route_after_verify(s: State) -> str:
    if not s["issues"]:
        return "rules"
    return "extract" if len(s["attempts"]) < s.get("max_attempts", 2) else "flag"


def node_flag(s: State) -> State:
    return {"status": "flagged"}


def node_rules(s: State) -> State:
    res = check_all(to_planmodel(s["extraction"]))
    return {"rules": res, "status": s.get("status") or "verified"}


def build_graph():
    g = StateGraph(State)
    g.add_node("extract", node_extract)
    g.add_node("verify", node_verify)
    g.add_node("flag", node_flag)
    g.add_node("rules", node_rules)
    g.add_edge(START, "extract")
    g.add_conditional_edges("extract", route_after_extract, {"verify": "verify", "end": END})
    g.add_conditional_edges("verify", route_after_verify, {"rules": "rules", "extract": "extract", "flag": "flag"})
    g.add_edge("flag", "rules")
    g.add_edge("rules", END)
    return g.compile()


GRAPH = build_graph()


def run(image: str, model: str, effort: str = "medium", max_attempts: int = 2) -> State:
    return GRAPH.invoke({"image": image, "model": model, "effort": effort, "max_attempts": max_attempts,
                         "attempts": [], "issues": []})
