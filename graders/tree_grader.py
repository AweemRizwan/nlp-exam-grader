"""Parse-tree grading with Zhang-Shasha tree edit distance."""
from __future__ import annotations

from nltk.tree import Tree
from zss import Node, simple_distance

from graders import certainty, result


def parse_tree(text: str) -> Tree:
    """Parse ``(S (NP ...))`` or ``[S [NP ...]]`` notation. Raises ``ValueError`` if malformed."""
    text = (text or "").strip().replace("[", "(").replace("]", ")")
    if not text.startswith("("):
        raise ValueError("tree must start with a bracket")
    return Tree.fromstring(text)


def to_zss(node: Tree | str) -> Node:
    """Convert an nltk Tree to zss Nodes. Labels upper-cased, leaves lower-cased."""
    if isinstance(node, str):
        return Node(node.lower())
    z = Node(str(node.label()).upper())
    for child in node:
        z.addkid(to_zss(child))
    return z


def count_nodes(node: Node) -> int:
    return 1 + sum(count_nodes(c) for c in Node.get_children(node))


def grade_tree(student_tree: str, reference_tree: str, max_marks: float) -> dict:
    """Score = max(0, 1 - TED / max(|ref|, |student|)) * max_marks."""
    try:
        student = to_zss(parse_tree(student_tree))
    except ValueError:
        return result(0.0, 1.0, "Invalid bracket syntax")
    reference = to_zss(parse_tree(reference_tree))

    distance = simple_distance(reference, student)
    ref_n, stu_n = count_nodes(reference), count_nodes(student)
    fraction = max(0.0, 1.0 - distance / max(ref_n, stu_n))

    feedback = [f"Tree edit distance: {distance:g} (reference {ref_n} nodes, yours {stu_n})."]
    feedback.append("Exact match with the reference tree." if distance == 0 else
                    f"Structural similarity {fraction:.0%}.")
    return result(fraction * max_marks, certainty(fraction), feedback)
