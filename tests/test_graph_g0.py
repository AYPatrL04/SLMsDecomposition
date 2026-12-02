"""G0 (plan Section 40): the graph built from facts, path recovery and the shape check."""
import importlib.util
from pathlib import Path

from slm_decomposition.source_check import parse_fact

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("graph_g0", ROOT / "experiments/5-graph-construction/analysis/graph_g0.py")
g0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g0)

FACTS = [parse_fact(s) for s in (
    "Ava has 7 mugs.", "Ben has 2 mugs more than Ava.", "Cal has 3 mugs fewer than Ben.",
    "Dan has 4 mugs.", "Eve has 5 mugs more than Dan.", "Ava has 9 cups.")]


def test_path_from_anchor():
    graph, anchors = g0.adjacency(FACTS, "mugs")
    assert g0.path_to(graph, anchors, "cal") == (["ava", "ben", "cal"], [7, 9, 6])
    assert g0.path_to(graph, anchors, "zed") is None


def test_shape_accepts_two_anchored_paths_and_rejects_a_branch():
    assert g0.shape_ok(FACTS, "mugs", ("cal", "eve"))
    assert not g0.shape_ok(FACTS + [parse_fact("Fay has 1 mugs more than Ben.")], "mugs", ("cal", "eve"))
    assert not g0.shape_ok(FACTS, "mugs", ("ben", "eve"))


def test_a_flipped_direction_keeps_the_shape():
    flipped = [parse_fact("Ben has 2 mugs fewer than Ava.") if f == FACTS[1] else f for f in FACTS]
    assert g0.shape_ok(flipped, "mugs", ("cal", "eve"))


def test_grounding():
    fact = parse_fact("Ben has 2 mugs more than Ava.")
    assert g0.grounded(fact, "Ben has two more mugs than Ava.", [])
    assert not g0.grounded(fact, "Ben has three more mugs than Ava.", [])
    assert g0.grounded(fact, "He has 2 more mugs than Ava.", ["Ben likes mugs."])


def _load(name):
    s = importlib.util.spec_from_file_location(name, ROOT / f"experiments/5-graph-construction/analysis/{name}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def test_g1_candidates_flip_one_comparison_at_a_time():
    mk = _load("make_g1")
    text, flips = mk.candidates("Ava has 7 mugs.\nBen has 2 mugs more than Ava.\nCal has 3 mugs less than Ben.")
    assert flips == ["Ava has 7 mugs.\nBen has 2 mugs fewer than Ava.\nCal has 3 mugs less than Ben.",
                     "Ava has 7 mugs.\nBen has 2 mugs more than Ava.\nCal has 3 mugs more than Ben."]
    assert mk.candidates("Ava has 7 mugs.") is None and mk.candidates("None") is None


def test_g1_auroc_and_risk_curve():
    import sys
    sys.path.insert(0, str(ROOT / "experiments/5-graph-construction/analysis"))
    g1 = _load("graph_g1")
    assert g1.auroc([3, 2, 1, 0], [True, True, False, False]) == 1.0
    assert g1.auroc([1, 1], [True, False]) == 0.5
    assert list(g1.risk_curve([1, 1, 0], [1, 0, 1])) == [0.5, 0.5, 2 / 3]
