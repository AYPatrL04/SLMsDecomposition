"""MuSiQue reader swap (December 6, diagnostic): the first version's pipeline with only the hop reader replaced.

Everything is as in `u1-v100-eval-1/out/hybrid` (the first version on the same 500 V100 dev questions: the selected
0.8B translator writes the hop lines, code builds the graph and composes the answer, top 10 paragraphs per hop,
greedy, batch 8), except that reading hops go to a FROZEN Qwen3.5-4B given the same read prompt (the trained reader's
instruction ends "End with 'Value: <answer>'", cap 64). If accuracy moves toward or past the frozen 4B answering whole
questions, the 0.8B reader is the limit. This is a diagnostic, not the method: the method is all 0.8B.

`unified_eval.run` is used unchanged with a runner that sends the translator role to the 0.8B adapter and the solver
role to the frozen 4B. Because `run` requires a solver path, `--solver` names a small JSON marker that records the
frozen reader; its hash is what the manifest's adapter entry holds.

    python experiments/10-unified/analysis/reader_swap.py --inputs PANELS/inputs.json.gz --translator T.pt \
        --output OUT --marker MARKER.json
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src")]

from slm_decomposition import unified_eval as infer  # noqa: E402
from slm_decomposition.common import load_config, select_model  # noqa: E402


class SplitRunner:
    """Translator on the 0.8B with its adapter; solver (hop reader) on the frozen 4B."""

    def __init__(self, config, translator, batch_size):
        small = infer.AdapterRunner(select_model(config, "0.8b"), {"translator": translator}, batch_size)
        large = infer.AdapterRunner(select_model(load_config(Path(config["_path"])), "4b"), {"solver": None}, batch_size)
        self.runners = {"translator": small, "solver": large}
        self.hashes = {**small.hashes, **large.hashes}
        self.weights_id = hashlib.sha256(json.dumps(self.hashes, sort_keys=True).encode()).hexdigest()

    def generate(self, requests):
        by_role = defaultdict(list)
        for request in requests:
            if request["role"] not in self.runners:
                raise ValueError(f"no model for role {request['role']}")
            by_role[request["role"]].append(request)
        return [row for role, batch in by_role.items() for row in self.runners[role].generate(batch)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--translator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--marker", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/unified-translator.yaml")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int)
    a = parser.parse_args()
    config = load_config(a.config)
    config["_path"] = str(a.config)
    four_b = select_model(load_config(a.config), "4b")["model"]
    a.marker.parent.mkdir(parents=True, exist_ok=True)
    a.marker.write_text(json.dumps({"hop_reader": "frozen", "checkpoint": four_b["checkpoint"],
                                    "revision": four_b["revision"], "prompt": "unified READ instruction", "cap": 64},
                                   indent=1))
    args = argparse.Namespace(
        inputs=a.inputs, output=a.output, config=a.config, model="0.8b", translator=a.translator, solver=a.marker,
        peer_translator=None, peer_solver=None, verifier=None, verifier_real=None, whole_adapter=None, policy=None,
        arm="hybrid", self_review=False, action_fields=False, mixed_adapter_layouts=False, reject_caps=False,
        risk=None, keep=10, batch_size=a.batch_size, tasks=["hops"], limit=a.limit)
    infer.run(args, runner=SplitRunner(config, a.translator, a.batch_size))


if __name__ == "__main__":
    main()
