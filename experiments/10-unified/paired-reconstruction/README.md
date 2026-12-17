# E10 paired reconstruction

From the repository root, with Python 3.11+ and NumPy and Matplotlib installed:

```bash
P=experiments/10-unified/paired-reconstruction
python "$P/replay.py" --output runs/paired-report
```

This CPU command creates `RESULTS.md` and three SVG figures. The bundled readout was
checked with NumPy 2.5.4 and Matplotlib 3.11.2. No model download is needed for replay.
The expected sentence-minus-whole differences are +15.47 pp on MathGAP and +26.81 pp on
CLUTRR. Seed 3 has 895/1,280 correct answers with either score. Errors among the 640
highest-ranked answers change from 63 to 2. The retained questions can change.

## Measurements

`cases.tsv.xz` is an XZ-compressed TSV with 120 development rows, 3,080 E10 cases for
each of seeds 17 and 2, and 1,280 fixed-answer comparisons for seed 3. Group and case
ordinals retain the sort order used by the paired bootstrap. They repeat across seeds.
The rewording flag identifies designated frames. The table contains no source text,
answer keys, model text or weights.

Columns A/B compare sentence and whole for the first two seeds, then own and peer-assisted
scoring on identical sentence outputs for seed 3. State 0/1/2 means refusal, wrong answer
or correct answer. Increasing dense ranks retain ties, with missing scores and refusals
last. Pointer and picked use 0/1/2 for unavailable, miss and hit. Chance and random
are exact fractions for the labelled-event and translated-line pools respectively.
Bad counts incorrect translated units. Restored indicates that replacing the selected
line with the reference recovered the answer. A dash marks an inapplicable diagnostic.
The hit and multiplicity analysis was exploratory. This reuses previously studied cases.

## Optional fresh model run

Use a new working directory. The original execution used the repository source at
`a74dd80`, Python 3.12, PyTorch 2.7.1+cu128, Transformers 5.22.2, BF16 and SDPA on an
RTX 5080. The repository dependency pin for Transformers differs. Use the recorded
version in a separate environment with NumPy, PyYAML, filelock and accelerate.
The pinned Qwen3.5-0.8B base model must be cached or available for download.
Set `MUSIQUE` to the MuSiQue-Ans v1.0 training JSONL and `CLUTRR` to the directory
containing `names.csv` from [the pinned checkout](https://github.com/facebookresearch/clutrr/tree/4f65217eee495b7e7ef6262f6916487e3e4d62c7).
Preparation verifies both sources. Omit both arguments to export only the development
panel and public E10 inputs.

```bash
set -eu
export PYTHONPATH=src:.
P=experiments/10-unified/paired-reconstruction
D=runs/paired-fresh
R="$D/raw"
python "$P/prepare.py" --musique "$MUSIQUE" --clutrr "$CLUTRR" --output "$D"

fit() {
    python -m slm_decomposition.train --config "$D/train/$1.yaml" --seed "$2" \
        --output "$D/$1-$2" --stop-after "$3"
}
emit() {
    python "$P/generate.py" --arm "$1" --config "$D/train/$1.yaml" \
        --weights "$D/$1-$2/adapter.pt" --inputs "$D/$3/inputs.json.gz" --output "$R/$4/$1"
}
for s in 17 2; do
    if [ "$s" = 17 ]; then step=1000; panel=e10; else step=2000; panel=seed2/e10; fi
    fit sentence "$s" 10000
    fit whole "$s" "$step"
    for arm in sentence whole; do
        if [ "$s" = 17 ]; then emit "$arm" 17 dev dev; fi
        emit "$arm" "$s" e10 "$panel"
    done
done
fit sentence 3 10000
emit sentence 3 quantity seed3
python "$P/generate.py" --arm cross --config "$D/train/sentence.yaml" \
    --inputs "$D/quantity/inputs.json.gz" --weights "$D/sentence-3/adapter.pt" \
    --source "$R/seed3/sentence" --peer "$D/sentence-2/adapter.pt" --output "$R/seed3/peer"
python "$P/extract.py" --inputs "$D" --raw "$R" --output "$D/fresh.tsv.xz"
python "$P/replay.py" --data "$D/fresh.tsv.xz" --output "$D/report"
```

The development-selected whole checkpoints retain the 4,000-update schedule.
A fresh run trains all five adapters. The archived execution reused the seed-17
sentence adapter and its development outputs. Only extraction reads evaluation
keys after inference. Numerical drift is possible. The scripts were checked with
reconstructed inputs and the completed generation ledgers. The portable entry
points have not been used for another full GPU training run.
