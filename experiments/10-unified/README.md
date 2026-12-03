# Part 10: one translator, one step solver and one small verifier across task types (plan Sections 46–47)

Every task (MathGAP, CLUTRR, ProofWriter, MuSiQue, MedCalc) is translated into one intermediate representation (IR): typed lines tied to their source sentence. One graph builder turns them into steps (child problems), and one executor runs the formal steps with code: the general formal-logic verifier. The same graph is the step-by-step visualisation of what happened. The aim is to train **one** 0.8B translator and **one** 0.8B step solver on all tasks, with a small verifier for word matching and confidence, and to measure how far this generalizes and what a small model can verify.

**Status:** U0 reproduced all 6,912 dev answers, with gold hop answers supplied for MuSiQue. The selected U1 comparison, MathGAP cap intervention, U2 verifier comparison and MuSiQue development follow-ups are complete. [Development results and error audits](../../docs/REPORT.md#1123-u1-development-results-and-the-two-checks-before-u3-december-2-2026)

## Files

- `src/slm_decomposition/unified.py`: the IR parser (line kinds quantity, kinship, property, rule, hop, parameter, none), the graph builder (one per line family, one shared step format) and the executor (code for formal steps, a reader for hops).
- `analysis/make_u0.py`: converts each task's gold dev data to the IR, builds and executes, and writes `results/u0.json` and example graphs (`runs/local/u0-examples.json`).
- `analysis/render_graph.py`: the visualiser. One HTML page of step graphs; each box is a step with its value and source sentence.
- `analysis/make_u1.py` → `runs/local/u1/{translator,solver}.json.gz`: the U1 gold mixtures (translator 34,503 examples, step solver 28,603), with each task capped at 8,000. Configs: `configs/unified-translator.yaml`, `configs/unified-solver.yaml`; the trainer's `examples` role reads them.
- Tests: `tests/test_unified.py` and `tests/test_unified_eval.py`.

## Runs

| Run | Ran on | What it does |
|---|---|---|
| [`u1-train-1`](specs/u1-train.json) | A6000 (complete) | trains the unified 0.8B translator, then the unified 0.8B step solver |

Run from the repository root.

- `python experiments/10-unified/analysis/make_u0.py --output experiments/10-unified/results/u0.json --examples runs/local/u0-examples.json`
- `python experiments/10-unified/analysis/render_graph.py runs/local/u0-examples.json runs/local/u0-viewer.html`

## Evaluation run order

| Spec | Inputs | Outputs |
|---|---|---|
| [U1 checkpoint sweep](specs/u1-sweep.json) | Fetched seed-17 checkpoints | Macro development accuracy by checkpoint and selected translator and solver weights |
| [U1 baseline evaluation](specs/u1-eval.json) | Selected weights and the existing task adapters | Matched code and learned execution arms, four task-specific translators, the B0 MathGAP solver and frozen MuSiQue controls |
| [U1 MathGAP cap intervention](specs/u1-mathgap-uncapped.json) | Original translator mixture, full capped translator and fixed solver | Matched capped versus uncapped development comparison, broken down by wording and task |
| [MuSiQue retrieval comparison](specs/u1-musique-retrieval-dev.json) | Full-epoch U1 adapters, MuSiQue dev | Matched top-10 and all-paragraph results with frozen 4B CoT on the same GPU |
| [MuSiQue hop controls](specs/u1-musique-hop-controls-dev.json) | Full-epoch U1 solver, MuSiQue dev annotations | Gold decomposition and bridge controls with and without guaranteed annotated support |
| [U2 seed 2 and synthetic verifier](specs/u2-train.json) | U1 gold mixtures | Two second-seed adapters and V-synth |
| [U2 real-error verifier](specs/u2-real-train.json) | The same U1 mixtures | Parent-disjoint mining folds, predictions from their held-out parents, and matched-size V-real |
| [U2 evaluation](specs/u2-eval.json) or [with V-real](specs/u2-eval-real.json) | Selected U1 weights and the U2 reviewers | Per-boundary AUROC, full accuracy, AURC, pointing, calibration and compute on shared outputs |

Run each spec with the repository’s [local launcher](../../pipeline/README.md). The default inputs point to the fetched U1 run and to upstream runs under the default local root. Pass dependency files through the launcher’s input overrides for another run root. Use a new run ID when changing a spec. The checkpoint sweep and baseline evaluation are development experiments.

The panel builder, `analysis/make_u_eval.py`, produces `inputs.json.gz` for inference and `references.json.gz` for scoring. Inference runs through `slm_decomposition.unified_eval` and writes a manifest, prediction events, dependency graphs and resource counts. `slm_decomposition.unified_metrics` scores the outputs and keeps MathGAP renderings and ProofWriter theory questions together when splitting or bootstrapping. The verifier-training builder uses the U1 training mixtures. The graph visualizer accepts a run’s `outputs.json` and highlights the stopping step for review. U2 compares checks on shared predictions and keeps the coverage of hop labels visible when generated and annotated decompositions differ.

- Build the uncapped mixture with `python experiments/10-unified/analysis/uncap_mathgap.py --output runs/local/u1-mathgap-uncapped` before launching the MathGAP intervention.
- Run `python experiments/10-unified/analysis/read_u_dev.py u2 --root PATH/TO/OUT --output comparison.json` on fetched U2 output for paired boundary AUROC and task-level risk-coverage results against two-seed cross-scoring.

### Freeze and replay U3

Use explicitly reserved inputs and references prepared with `make_u_eval.py --panel TASK DIRECTORY STEM`. A matching hash proves which files were used. The holdout provenance records how they were reserved. Choose the U2 method and the target risk on development data before running the holdout.

```sh
python -m slm_decomposition.unified_metrics freeze \
  --run runs/local/u2-eval-1/out/full \
  --inputs runs/local/u2-eval-1/out/panels/inputs.json.gz \
  --references runs/local/u2-eval-1/out/panels/references.json.gz \
  --holdout-inputs HOLDOUT/inputs.json.gz --holdout-references HOLDOUT/references.json.gz \
  --method own --risk 0.1 --split-provenance 'Describe the reserved split and its allocation' \
  --output runs/local/u3-policy.json

python experiments/10-unified/specs/make_u_specs.py \
  --policy runs/local/u3-policy.json --risk 0.1 \
  --holdout-inputs HOLDOUT/inputs.json.gz --holdout-references HOLDOUT/references.json.gz \
  --output runs/local/u3-specs
python pipeline/local.py runs/local/u3-specs/u3-holdout.json --gpus 0
```

The commands show the own-probability policy as an example. Substitute the method chosen on dev. Use `--real` when freezing from the evaluation that includes V-real. The U3 spec compares live prefix stopping with a full execution at the same cutoff and with final-output probability. Both use the frozen accelerator class, dtype, versions, checkpoints and inference settings. Wall time describes the invocation. Per-item calls and tokens include the computation a standalone policy would request, even when identical requests share cache entries in a run.
