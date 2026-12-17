"""Prepare the two-task reconstruction from a clean checkout, without model calls.

The published E10 inputs and the previously used 120-case development subset
are always exported. Supply --musique for training mixtures and --clutrr for
the E10 scoring keys. Keep scoring keys out of all model requests.
"""
import argparse
from contextlib import redirect_stdout
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[3]
PART = ROOT / "experiments/10-unified"
sys.path[:0] = [str(ROOT / "src"), str(PART / "analysis")]

import make_e10_panels as panels
import make_e2a_whole as whole
import make_u1
import make_u_eval as evaluation
from slm_decomposition import clutrr, fuzzy, polarity
from slm_decomposition.common import read_json, sha256, write_json
from slm_decomposition.panels import write_gz

DATA = ROOT / "data"
MUSIQUE = "83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a"
# Hash decompressed JSON bytes so gzip headers and compression versions may differ.
EXPECTED = {
    "train/sentence": "b2cb20374956ce6e8029c5f5c4421b6308243764f98faa7c4562cb9aac061ec9",
    "train/whole": "f359ce0d902f038d67ca69abb271e18a2b3288108064a7e60644bbc50ccc7fab",
    "dev/inputs": "03e507421733b524e88de6e7de97ca673b80d6c93690dc40b2a750d3bafb0083",
    "dev/references": "03535d282bb9cdfa359cf242576f8da2d57385a74eed465abcd0f44782ab97fa",
    "e10/inputs": "56a0793655943a4248eec1bb8d05e110d872a829a08cceb532ba20dbcd56eb6c",
    "e10/references": "811321e8d226d326f3001319fbccbe2e9248a7b9be3a8bc1b35235eef3824680",
    "quantity/inputs": "6a4bb30846f80e5a6112928dceede0c2d83f16f244d8c6401e5465464c412359",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def training(source, tmp, out):
    require(sha256(source) == MUSIQUE, "Expected MuSiQue-Ans v1.0 training JSONL")
    # U1's translator is the only learned component used by these two formal tasks.
    mixture = make_u1.translator([r for r in make_u1.musique_rows(source) if r["answerable"]])
    original = tmp / "u1.json.gz"
    make_u1.write(original, mixture)
    with redirect_stdout(io.StringIO()):
        polarity.training(original, tmp)
    whole.E2D = tmp / "manifest.json"
    math, applied = whole.mathgap()
    require(applied == 400, "Unexpected polarity rewordings")
    for arm, rows, epochs, updates in (
        ("sentence", read_json(tmp / "translator.json.gz"), 2, 10000),
        ("whole", math + whole.clutrr(), 8, 4000),
    ):
        write_gz(out / "train" / f"{arm}.json.gz", rows)
        config = yaml.safe_load((ROOT / "configs/e2-capacity.yaml").read_text())
        config["data"]["train"] = f"{arm}.json.gz"
        config["training"].update(parents=len(rows), epochs=epochs, planned_updates=updates)
        (out / "train" / f"{arm}.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf8")


def development(out):
    # Recreate the old source-only selection, grouping the three MathGAP renderings.
    def rank(name):
        return hashlib.sha256(("controlled-context-2026-12-11|" + name).encode()).digest()

    cases, refs = [], {}
    for depth in (8, 16, 32):
        folder = DATA / "phase2"
        originals = read_json(folder / f"D{depth}-F0-dev.references.json.gz")
        groups = set(sorted({r["canonical"]["id"] for r in originals.values()}, key=rank)[:8])
        for tier in ("F0", "F1", "F2"):
            stem = f"D{depth}-{tier}-dev"
            labels = read_json(folder / f"{stem}.references.json.gz")
            for case, ref in evaluation.prepare("quantity", folder, [stem]):
                row = labels[case["id"].rsplit("/", 1)[1]]
                if row["canonical"]["id"] in groups:
                    cases.append(case)
                    endpoints = [dict(name=c["name"], unit=row["unit"], value=c["value"]) for c in row["children"]]
                    refs[case["id"]] = dict(ref, stratum=f"D{depth}/{tier}", endpoints=endpoints)
    stories = evaluation.prepare("kinship", DATA / "clutrr", ["dev"])
    for case, ref in sorted(stories, key=lambda pair: rank(pair[0]["id"]))[:48]:
        cases.append(case)
        refs[case["id"]] = dict(ref, stratum="kinship")
    write_gz(out / "dev/inputs.json.gz", cases)
    write_gz(out / "dev/references.json.gz", refs)


def keys(source, tmp, published, out):
    # Replay the fixed generators and require every published input and reference
    # digest to match. This avoids reading unrelated historical exclusion panels.
    expected = read_json(DATA / "e10/manifest.json")
    ext = read_json(DATA / "clutrr/manifest.json")["source"]
    for filename, wanted in ext["files"].items():
        require(sha256(source / filename) == wanted, f"Unexpected CLUTRR source {filename}")
    taken, stems = set(), []
    for panel, (depths, n) in panels.MATHGAP.items():
        worlds = fuzzy.draw_cases(panels.PREFIX.format(panel=panel), n, depths, taken)
        for tier in panels.TIERS:
            stem = f"{panel}-{tier}-e10"
            stems.append(stem)
            pairs = [fuzzy.render(world, ref, tier) for world, ref in worlds]
            write_gz(tmp / f"mathgap/{stem}.inputs.json.gz", [c for c, _ in pairs])
            write_gz(tmp / f"mathgap/{stem}.references.json.gz", {c["id"]: r for c, r in pairs})
    polarity.PANEL_STEMS = stems
    with redirect_stdout(io.StringIO()):
        polarity.panels(tmp / "mathgap", tmp / "mathgap-frames")
    require(expected["clutrr"]["dropped_as_seen"] == 0, "The CLUTRR split requires extra exclusions")
    rules, names, pools, _ = clutrr.load_source(source)
    stories = clutrr.build(panels.CLUTRR_SPLIT, 0, rules, names, pools, spec=clutrr.SPLITS["test"])
    write_gz(tmp / "clutrr/e10.inputs.json.gz", [{k: r[k] for k in ("id", "k", "document", "question")} for r in stories])
    write_gz(tmp / "clutrr/e10.references.json.gz", {r["id"]: dict(r["reference"], k=r["k"]) for r in stories})

    hashes = {"mathgap/" + k: h for k, h in expected["mathgap"]["files"].items()}
    hashes.update(expected["clutrr"]["files"])
    for stem, item in expected["mathgap"]["held_out_frames"]["panels"].items():
        for kind in ("inputs", "references"):
            hashes[f"mathgap-frames/{stem}.{kind}.json.gz"] = item[kind + "_sha256"]
    require(len(hashes) == 26, "Unexpected E10 source count")
    for name, wanted in hashes.items():
        with gzip.open(tmp / name) as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == wanted, f"Source mismatch for {name}")
    cases, refs = [], {}
    for task, folder, stem in read_json(DATA / "e10/panel/manifest.json")["sources"]:
        if task in ("quantity", "kinship"):
            for case, ref in evaluation.prepare(task, tmp / Path(folder).name, [stem]):
                cases.append(case)
                refs[case["id"]] = ref
    require(cases == published, "Rebuilt inputs differ from the original E10 panel")
    write_gz(out / "e10/references.json.gz", refs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory")
    parser.add_argument("--musique", type=Path, help="musique_ans_v1.0_train.jsonl for training")
    parser.add_argument("--clutrr", type=Path, help="CLUTRR checkout directory containing names.csv for E10 scoring")
    args = parser.parse_args()
    require(not args.output.exists(), "Refusing to overwrite an existing output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as work:
        tmp = Path(work)
        out = tmp / "prepared"
        cases = [c for c in read_json(DATA / "e10/panel/inputs.json.gz") if c["task"] in ("quantity", "kinship")]
        write_gz(out / "e10/inputs.json.gz", cases)
        write_gz(out / "quantity/inputs.json.gz", [c for c in cases if c["task"] == "quantity"])
        development(out)
        if args.musique:
            training(args.musique, tmp, out)
        if args.clutrr:
            keys(args.clutrr, tmp, cases, out)
        digest = {}
        for name, wanted in EXPECTED.items():
            if (name.startswith("train/") and not args.musique) or (name == "e10/references" and not args.clutrr):
                continue
            with gzip.open(out / (name + ".json.gz")) as f:
                digest[name] = hashlib.file_digest(f, "sha256").hexdigest()
            require(digest[name] == wanted, f"Payload mismatch for {name}")
        write_json(out / "manifest.json", dict(sha256_decompressed=digest, e10_source_hashes_verified=26 if args.clutrr else 0))
        out.rename(args.output)
    print(json.dumps({"ready": sorted(digest), "e10_cases": len(cases)}))


if __name__ == "__main__":
    main()
