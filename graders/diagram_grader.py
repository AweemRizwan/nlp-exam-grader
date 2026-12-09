"""Graph grading for flowcharts / FSAs / pipelines written as edge lists.

Format, one edge per line: ``Source -> Target : Label`` or ``Source -> Target``.
Chains are allowed: ``A -> B : x -> C : y`` means A->B (x) and B->C (y).
"""
from __future__ import annotations

import re

import networkx as nx

from graders import certainty, result

NODE_WEIGHT, EDGE_WEIGHT = 0.4, 0.6


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def parse_edges(text: str) -> tuple[nx.DiGraph, list[str]]:
    """Build a DiGraph from an edge list. Returns (graph, unparseable_lines)."""
    graph, bad = nx.DiGraph(), []
    for line in (text or "").splitlines():
        if not line.strip():
            continue
        segments = line.split("->")
        source = _norm(segments[0].split(":")[0])
        if len(segments) < 2 or not source:
            bad.append(line.strip())
            continue
        for seg in segments[1:]:
            target, _, label = seg.partition(":")
            target = _norm(target)
            if not target:
                bad.append(line.strip())
                break
            graph.add_edge(source, target, label=_norm(label))
            source = target
    return graph, bad


def _f1(matched: int, n_ref: int, n_student: int) -> float:
    if not n_ref and not n_student:
        return 1.0
    precision = matched / n_student if n_student else 0.0
    recall = matched / n_ref if n_ref else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def grade_diagram(student_edges: str, reference_edges: str, max_marks: float) -> dict:
    """Score = (0.4 * node F1 + 0.6 * labeled-edge F1) * max_marks."""
    student, bad = parse_edges(student_edges)
    reference, _ = parse_edges(reference_edges)
    if student.number_of_nodes() == 0:
        return result(0.0, 1.0, "No valid edges found. Use `Source -> Target : Label`.")

    ref_nodes, stu_nodes = set(reference.nodes), set(student.nodes)
    ref_edges = {(u, v, d) for u, v, d in reference.edges(data="label")}
    stu_edges = {(u, v, d) for u, v, d in student.edges(data="label")}

    node_f1 = _f1(len(ref_nodes & stu_nodes), len(ref_nodes), len(stu_nodes))
    edge_f1 = _f1(len(ref_edges & stu_edges), len(ref_edges), len(stu_edges))
    fraction = NODE_WEIGHT * node_f1 + EDGE_WEIGHT * edge_f1

    feedback = [f"Node F1 {node_f1:.0%}, edge F1 {edge_f1:.0%}."]
    feedback += [f"✗ Missing node: {n}" for n in sorted(ref_nodes - stu_nodes)]
    feedback += [f"✗ Extra node: {n}" for n in sorted(stu_nodes - ref_nodes)]
    for u, v, label in sorted(ref_edges - stu_edges):
        if student.has_edge(u, v):
            feedback.append(f"✗ Wrong label on {u} -> {v}: expected '{label}', got '{student.edges[u, v]['label']}'")
        else:
            feedback.append(f"✗ Missing edge: {u} -> {v}" + (f" : {label}" if label else ""))
    feedback += [f"✗ Extra edge: {u} -> {v}" for u, v, _ in sorted(stu_edges - ref_edges) if not reference.has_edge(u, v)]
    feedback += [f"Ignored unparseable line: {line}" for line in bad]
    return result(fraction * max_marks, certainty(fraction), feedback)
