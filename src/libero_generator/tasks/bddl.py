"""Minimal BDDL reader: the s-expression tree, the goal literals and the language instruction."""
from __future__ import annotations

import re
from pathlib import Path


def parse_sexp(text: str):
    tokens = re.findall(r"\(|\)|[^\s()]+", re.sub(r";[^\n]*", "", text))
    stack = [[]]
    for t in tokens:
        if t == "(":
            stack.append([])
        elif t == ")":
            done = stack.pop(); stack[-1].append(done)
        else:
            stack[-1].append(t)
    return stack[0]


def _find(tree, head: str):
    for node in tree:
        if isinstance(node, list):
            if node and node[0] == head:
                return node
            hit = _find(node, head)
            if hit is not None:
                return hit
    return None


def goal_literals(bddl_text: str) -> list[tuple]:
    """Goal as a list of (predicate, arg, ...) tuples; a top-level And is flattened."""
    goal = _find(parse_sexp(bddl_text), ":goal")
    if goal is None:
        return []
    body = goal[1] if len(goal) > 1 else []
    lits = body[1:] if body and str(body[0]).lower() == "and" else [body]
    return [tuple(str(x) for x in lit) for lit in lits if lit]


def language(bddl_text: str) -> str:
    m = re.search(r"\(:language\s+([^)]*)\)", bddl_text)
    return m.group(1).strip() if m else ""


def read(path: str | Path) -> str:
    return Path(path).read_text()
