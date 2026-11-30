"""Re-test the frozen D8 and D16 hypotheses with conditions replaced by the re-runs with the trace fixes.

Exploratory (REPORT.md, Section 7.7): the frozen P5 analysis is not changed. For each seed, every condition
that has an exploratory re-run under runs/a6000/p5x-* replaces the frozen one; every other condition
comes from the frozen P5 run. Holm is recomputed within each family and seed, as in the frozen analysis.

Usage: python experiments/1-ladder/analysis/retest_with_fixes.py [output.json]
"""
import copy
import json
import sys
from pathlib import Path

from slm_decomposition import ladder_score as ls
from slm_decomposition.common import load_config, read_json

FROZEN = {"s17": "runs/a6000/p5-confirm-s17-1/out", "s2": "runs/a6000/p5-confirm-seeds-1/out",
          "s3": "runs/a6000/p5-confirm-s3-1/out"}
# (panel, condition) -> run folder pattern of the re-run with the fixes
RERUNS = {("D8", "L1"): "runs/a6000/p5x-l1-fix-1/out/{s}-d8",
          ("D8", "L1m"): "runs/a6000/p5x-flat-fix-1/out/{s}-d8-l1m",
          ("D16", "B4"): "runs/a6000/p5x-flat-fix-1/out/{s}-d16",
          ("D16", "L1p"): "runs/a6000/p5x-l1p-fix-1/out/{s}-d16",
          ("D16", "L1"): "runs/a6000/p5x-l1d16-fix-1/out/{s}-d16"}
SHOWN = ["H1", "H2a", "H2b", "H2c", "H2d", "H3a", "H3b", "H4", "H5", "H6"]


def masks_of(directory, settings, references, cases):
    manifest, rows, records = ls.load_run(directory)
    _, masks, gates, _ = ls.summarize(manifest, rows, records, references, settings, cases)
    return [row["id"] for row in rows], masks, gates


def main(output=None):
    settings = load_config("configs/ladder.yaml")["ladder"]
    analysis = settings["analysis"]
    result = {}
    for seed, base in FROZEN.items():
        raw, accuracy, replaced = {}, {}, []
        for panel in ("D8", "D16"):
            references = read_json(f"data/ladder/{panel}-confirm.references.json.gz")
            cases = {case["id"]: case for case in read_json(f"data/ladder/{panel}-confirm.inputs.json.gz")}
            ids, masks, gates = masks_of(f"{base}/{seed}-{panel.lower()}", settings, references, cases)
            for (p, condition), pattern in RERUNS.items():
                directory = Path(pattern.format(s=seed))
                if p != panel or not (directory / "ladder_scores.json").exists():
                    continue
                new_ids, new, _ = masks_of(directory, settings, references, cases)
                assert new_ids == ids, f"{directory}: different questions"
                accuracy[f"{panel} {condition}"] = (float(masks[condition].mean()), float(new[condition].mean()))
                masks[condition] = new[condition]
                replaced.append(f"{panel} {condition}")
            raw.update(ls.hypothesis_tests(masks, gates, analysis, panel))
        frozen = read_json(f"{base}/{seed}-hypotheses.json")["hypotheses"]
        tests = ls.holm(copy.deepcopy(raw), analysis["alpha"])
        print(f"== seed {seed[1:]}; replaced: {', '.join(replaced)}")
        for name, (old, new) in accuracy.items():
            print(f"   {name}: {old:.1%} -> {new:.1%}")
        for name in SHOWN:
            a, b = frozen[name], tests[name]
            low, high = b.get("ci95_pp", [float("nan")] * 2)
            print(f"   {name}: frozen {a['delta_pp']:+.1f}{' S' if a['supported'] else ''} | with fixes "
                  f"{b['delta_pp']:+.1f} [{low:+.1f}, {high:+.1f}] Holm p {b['holm_p']:.2g}{' S' if b['supported'] else ''}")
        result[seed] = {"replaced": replaced, "accuracy": accuracy, "hypotheses": tests}
    if output:
        Path(output).write_text(json.dumps(result, indent=1, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:])
