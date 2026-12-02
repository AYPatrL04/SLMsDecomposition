"""Plan Section 44, D0: a stratified sample of 500 MuSiQue-Ans v1.0 dev questions (by hop type; fixed seed),
split into public inputs (question, paragraphs, sub-question texts) and references (answer, aliases, hop answers,
supporting paragraphs). MuSiQue (Trivedi et al., TACL 2022) is distributed under CC BY 4.0.

    python -I experiments/9-musique/analysis/make_d0.py SOURCE/musique_ans_v1.0_dev.jsonl data/musique-d0
"""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys

N, SEED = 500, "d0|musique-ans-dev|2026-12-01"


def main():
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    rows = [json.loads(line) for line in source.open()]
    groups = defaultdict(list)
    for r in rows:
        groups[r["id"].split("__")[0]].append(r)
    rng = random.Random(SEED)
    picked = []
    for kind in sorted(groups):
        share = round(N * len(groups[kind]) / len(rows))
        picked += rng.sample(sorted(groups[kind], key=lambda r: r["id"]), share)
    picked = sorted(picked, key=lambda r: r["id"])[:N]
    inputs = [{"id": r["id"], "question": r["question"], "paragraphs": r["paragraphs"],
               "decomposition": [h["question"] for h in r["question_decomposition"]]} for r in picked]
    for case in inputs:
        for p in case["paragraphs"]:
            p.pop("is_supporting", None)
    references = {r["id"]: {"answer": r["answer"], "aliases": r["answer_aliases"], "kind": r["id"].split("__")[0],
                            "hops": [{"answer": h["answer"], "support": h["paragraph_support_idx"]}
                                     for h in r["question_decomposition"]]} for r in picked}
    out.mkdir(parents=True, exist_ok=True)
    digests = {}
    for name, data in (("dev500.inputs.json.gz", inputs), ("dev500.references.json.gz", references)):
        blob = json.dumps(data).encode()
        with gzip.open(out / name, "wb") as f:
            f.write(blob)
        digests[name] = hashlib.sha256(blob).hexdigest()
    (out / "manifest.json").write_text(json.dumps({"source": "MuSiQue-Ans v1.0 dev (musique_ans_v1.0_dev.jsonl)",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "n": len(inputs), "seed": SEED,
        "by_kind": {k: sum(r["id"].startswith(k + "__") for r in picked) for k in sorted(groups)},
        "sha256_of_decompressed_json": digests}, indent=1) + "\n")
    print(len(inputs), {k: sum(r["id"].startswith(k + "__") for r in picked) for k in sorted(groups)})


if __name__ == "__main__":
    main()
