"""Copies the fine-tuned weights worth keeping (positive or headline results) from runs/ into models/, and writes
models/registry.json with each file's SHA-256, base model, training recipe, source run and the evidence for it.
Weights stay out of Git (*.pt is ignored); this script, README.md and registry.json are tracked.

    python models/collect.py
"""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
REV = {"0.8b": "Qwen/Qwen3.5-0.8B@2fc06364715b", "2b": "Qwen/Qwen3.5-2B@15852e8c1636",
       "4b": "Qwen/Qwen3.5-4B@851bf6e806ef"}

# (folder/name, source under runs/, base size, what it does, evidence, data licence notes)
KEEP = [
    ("ladder/a1-seed17", "a6000/p2-router-2/out/a1/adapter.pt", "4b",
     "Ladder adapter A1 (seed 17): chunked short-call solving of MathGAP problems.",
     "P5 pre-registered: chunking beats whole-question solving on all seeds (e.g. D16 95.3% vs Direct 3.1%); REPORT Section 7.", "MathGAP"),
    ("ladder/a1-seed2", "a6000/p2-seeds-1/out/a1-s2/adapter.pt", "4b", "Ladder adapter A1, seed 2.", "P5 confirmation seed 2.", "MathGAP"),
    ("ladder/a1-seed3", "a6000/p2-seeds-1/out/a1-s3/adapter.pt", "4b", "Ladder adapter A1, seed 3.", "P5 confirmation seed 3.", "MathGAP"),
    ("mathgap-translator/t1a-0.8b", "a6000/t1a-sweep-1/out/a3-0.8b/adapter.pt", "0.8b",
     "MathGAP sentence translator A3 (T1a), the pipeline translator of C1-dev and B1.",
     "B1 pre-registered (768 fresh passages): with the trained 0.8B solver 69.8%, all four tests hold; REPORT 11.21.", "MathGAP"),
    ("mathgap-translator/t1a-2b", "a6000/t1a-sweep-1/out/a3-2b/adapter.pt", "2b", "MathGAP translator A3, 2B; a G1/B1 reviewer.",
     "G1: its probability finds flipped comparisons (AUROC up to 0.99 as P_other); REPORT 11.17.", "MathGAP"),
    ("mathgap-translator/t1a-4b", "a6000/t1a-sweep-1/out/a3-4b/adapter.pt", "4b", "MathGAP translator A3, 4B; a G1/B1 reviewer.",
     "G1: P_other AUROC 0.993 on the 4B's graphs; REPORT 11.17.", "MathGAP"),
    ("step-solver/b0-0.8b-u800", "a6000/sb-b0-0.8b-T-2/out/0.8b-T/checkpoint-800.pt", "0.8b",
     "Step solver, LoRA, update 800 (B0's chosen stop): solves k updates per call over a chain.",
     "B1 pre-registered: beats the frozen 2B (69.8% vs 61.8%, HB1) and matches the trained 4B (HB2); adds no errors (C1-dev, B1).", "MathGAP"),
    ("step-solver/b0-2b-u900", "a6000/sb-b0-2b-T-2/out/2b-T/checkpoint-900.pt", "2b", "Step solver, 2B, update 900.",
     "B0 dev 100/100/99.2% at k = 1/2/4; C1-dev 83.8% on translated graphs.", "MathGAP"),
    ("step-solver/b0-4b-u800", "a6000/sb-b0-4b-T-2/out/4b-T/checkpoint-800.pt", "4b", "Step solver, 4B, update 800.",
     "B1 HB2 comparison: 69.7% (the 0.8B is non-inferior).", "MathGAP"),
    ("step-solver/c1s-0.8b-seed2-u800", "v100/c1s-seeds-1/out/seed2/checkpoint-800.pt", "0.8b", "Step solver 0.8B, seed 2 (trained on V100).",
     "C1S: own loss 0.2% at k = 1 on translated graphs; REPORT 11.22.", "MathGAP"),
    ("step-solver/c1s-0.8b-seed3-u800", "v100/c1s-seeds-1/out/seed3/checkpoint-800.pt", "0.8b", "Step solver 0.8B, seed 3 (trained on V100).",
     "C1S: own loss 0.6% at k = 1; REPORT 11.22.", "MathGAP"),
    ("clutrr-translator/x2-0.8b", "a6000/x2-translate-2/out/clutrr-0.8b/adapter.pt", "0.8b",
     "CLUTRR sentence translator, seed 17; the 0.8B of every CLUTRR pipeline.",
     "Pre-registered fresh sets 4-6: neural pipeline 92.1-92.6%, rules-first 94.4-95.5%; R1/R2 hold; REPORT 11.9-11.16.", "CLUTRR (CC BY-NC 4.0): non-commercial"),
    ("clutrr-translator/x2-4b-u100", "a6000/x2-translate-2/out/clutrr-4b/checkpoint-100.pt", "4b", "CLUTRR translator 4B, X2's chosen stop (100 updates).",
     "X2 test: 66.2% alone; the earlier 4B partner (sets 3-4).", "CLUTRR (CC BY-NC 4.0): non-commercial"),
    ("clutrr-translator/l4-4b-seed17", "v100/l4-seed17-1/out/chosen/clutrr-4b.pt", "4b", "CLUTRR translator 4B on its full schedule, seed 17.",
     "F5 pre-registered: lifts the neural pipeline to 92.1-92.6% on fresh set 5 (HF1); REPORT 11.10.", "CLUTRR (CC BY-NC 4.0): non-commercial"),
    ("clutrr-translator/l4-4b-seed2", "v100/l4-seed2-1/out/chosen/clutrr-4b.pt", "4b", "CLUTRR translator 4B, full schedule, seed 2.", "F5 seeds: HF1-HF3 hold.", "CLUTRR (CC BY-NC 4.0): non-commercial"),
    ("clutrr-translator/l4-4b-seed3", "v100/l4-seed3-1/out/chosen/clutrr-4b.pt", "4b", "CLUTRR translator 4B, full schedule, seed 3.", "F5 seeds: HF1-HF3 hold.", "CLUTRR (CC BY-NC 4.0): non-commercial"),
    ("clutrr-translator/0.8b-seed2", "v100/s-seed2-1/out/clutrr-0.8b/adapter.pt", "0.8b", "CLUTRR translator 0.8B, seed 2.", "V3/V4 gains hold for seed 2; REPORT 11.6.", "CLUTRR (CC BY-NC 4.0): non-commercial"),
    ("clutrr-translator/0.8b-seed3", "v100/s-seed3-1/out/clutrr-0.8b/adapter.pt", "0.8b", "CLUTRR translator 0.8B, seed 3.", "V3/V4 gains hold for seed 3; REPORT 11.6.", "CLUTRR (CC BY-NC 4.0): non-commercial"),
    ("proofwriter-translator/pwl-0.8b", "v100/pwl-1/out/chosen/pw-0.8b.pt", "0.8b", "ProofWriter translator 0.8B, full schedule (chosen).",
     "Test 95.6%; REPORT 11.2.", "ProofWriter (CC BY)"),
    ("proofwriter-translator/pwl-4b", "v100/pwl-1/out/chosen/pw-4b.pt", "4b", "ProofWriter translator 4B, full schedule (chosen).",
     "Test 96.9% (from 94.8%); REPORT 11.2.", "ProofWriter (CC BY)"),
    ("medcalc-translator/x2-0.8b", "a6000/x2-translate-2/out/medcalc-0.8b/adapter.pt", "0.8b", "MedCalc parameter extractor 0.8B.",
     "Test 74.5% (frozen 4B step by step 63.0%); REPORT 11.13 and X2.", "MedCalc-Bench Verified (CC BY-SA 4.0)"),
    ("medcalc-translator/x2-4b-u250", "a6000/x2-translate-2/out/medcalc-4b/adapter.pt", "4b", "MedCalc parameter extractor 4B, 250 updates.",
     "Test 77.5%; REPORT 11.13 and X2.", "MedCalc-Bench Verified (CC BY-SA 4.0)"),
    ("unified/u1-translator", "a6000/u1-train-1/out/translator/adapter.pt", "0.8b",
     "Unified translator across MathGAP, CLUTRR, ProofWriter, MuSiQue, MedCalc (plan Section 46; final weights; checkpoints in runs/).",
     "PENDING: not yet evaluated (U1 evaluation next).", "mixed: CLUTRR NC, MedCalc CC BY-SA, MuSiQue/ProofWriter CC BY"),
    ("unified/u1-solver", "a6000/u1-train-1/out/solver/adapter.pt", "0.8b",
     "Unified step solver across MathGAP, CLUTRR, ProofWriter, MuSiQue (final weights; checkpoints in runs/).",
     "PENDING: not yet evaluated.", "mixed: CLUTRR NC, MuSiQue/ProofWriter CC BY"),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    registry = []
    for name, source, size, what, evidence, licence in KEEP:
        src = ROOT / "runs" / source
        dst = ROOT / "models" / f"{name}.pt"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or sha256(dst) != sha256(src):
            shutil.copy2(src, dst)
        registry.append({"name": name, "file": f"models/{name}.pt", "sha256": sha256(dst), "bytes": dst.stat().st_size,
                         "base_model": REV[size], "kind": "LoRA rank 16 (q, k, v, o)", "source": f"runs/{source}",
                         "what": what, "evidence": evidence, "data_licence": licence})
        print(f"{name}: {dst.stat().st_size / 1e6:.1f} MB")
    (ROOT / "models/registry.json").write_text(json.dumps(registry, indent=1) + "\n")


if __name__ == "__main__":
    main()
