# Sample paper (ICML 2026 format)

A draft paper built from the December 5, 2026 evidence in [REPORT.md](../REPORT.md), including the whole-output scoring audit, the matched 2WikiMultiHopQA control, and the secondary MuSiQue routing result. The main text centers on experiments with 0.8B models for every learned role. The draft uses the ICML 2026 style kit in blind-review mode. The conclusion and impact statement appear on page 8.

## Files

| Path | What it is |
|---|---|
| `main.pdf` | The compiled paper |
| `main.tex` | LaTeX source |
| `references.bib` | Bibliography |
| `icml2026.sty`, `icml2026.bst`, `fancyhdr.sty`, `algorithm.sty`, `algorithmic.sty` | Unmodified files from the official ICML 2026 style kit |
| `figures/` | Every figure as a PDF (used by the paper) and a 600-dpi PNG preview |
| `data/risk_coverage.json` | Risk–coverage curves exported from the E3 pilot outputs |
| `data/boundary_auroc.json` | Per-check AUROC values behind Figure 3 |
| `scripts/export_curves.py` | Writes `data/risk_coverage.json` from the run folders |
| `scripts/make_figures.py` | Draws every figure |
| `scripts/figstyle.py`, `venues.py`, `diagram.py` | Plot-style helpers (venue sizes and fonts; the pipeline diagram) |

## Build

```bash
cd docs/sample_paper
tectonic main.tex                 # or: pdflatex main && bibtex main && pdflatex main && pdflatex main
```

`main.tex` loads `fontenc` with T1 encoding, so the XeTeX-based tectonic build uses Times, as pdfLaTeX does. Figures embed Helvetica as TrueType, with no Type 3 fonts.

To redraw the figures, from the repository root:

```bash
PYTHONPATH=src .venv/bin/python docs/sample_paper/scripts/export_curves.py   # needs runs/v100/u2-v100-eval-1 and the e3-u1-*-pilot-1 runs
PYTHONPATH=src .venv/bin/python docs/sample_paper/scripts/export_curves.py --final-version   # Figure 5; needs runs/a6000/e3e5-e2d-a6000-1
<python with matplotlib> docs/sample_paper/scripts/make_figures.py
```

## Where each figure's numbers come from

| Figure in the PDF | File | Source |
|---|---|---|
| 1 Pipeline | `fig1_pipeline` | Illustrative example. The failure it shows (the held-out "would need N more to match" read as "more than") is the documented one from REPORT 11.25 |
| 2 Accuracy | `fig2_accuracy` | REPORT 11.24 (U1, task-specific), 11.25 and 11.30 (E4 frozen 0.8B; 2,048 tokens on MathGAP and ProofWriter), 11.27 (E4 B3, whole-question fine-tunes) and 11.41 (frozen 4B, cut-off answers rerun at 8,192 tokens; the 512-token 46.0% is the dotted line in panel b); 11.23 (MuSiQue controls) |
| 3 Which check | `fig4_checks` | `runs/v100/e3-u1-*-pilot-1/out/uncertainty/comparison.json`, `boundary` block |
| 4 Risk–coverage | `fig5_risk_coverage` | `data/risk_coverage.json` (AURCs match REPORT 11.25's E3 table exactly) |
| 5 Localization | `fig3_localization` | REPORT 11.16 (HR1); `experiments/8-b1-translated/results/verify_b1.json`; E3 comparison files (dev pointing) |
| 6 Wording | `fig6_wording` | REPORT 11.25 (MathGAP wording audit, E2-a table), 11.28 (E2-d seed 17; held-out frames pooled from `runs/a6000/e2-polarity-s17-1/out/wording_audit.json`) and 11.32 (seed 2, from `runs/a6000/e2-polarity-s2-1/out/wording_audit.json`) |
| 7 Cascade (appendix) | `fig7_cascade` | REPORT 11.16, "Every arm" |
| 8 B1 by panel (appendix) | `fig8_b1_panels` | `verify_b1.json`, `by_panel` |

LaTeX numbers the figures by where they float, so the figure numbers in the PDF differ from the file names.

## Evidence in the draft

- **Historical pre-registered evidence uses mixed-size components.** CLUTRR fresh set 6 pools 0.8B and 4B translators. MathGAP B1 uses a 0.8B solver in its main arm and 2B/4B sentence scores for the ranking and pointing endpoints. The final all-0.8B system is evaluated on development data, with fresh confirmation planned in [E10](../E10_PREREGISTRATION.md).
- **The draft follows the wording rules in [../PAPER_OUTLINE.md](../PAPER_OUTLINE.md), Section 8**:
  - cross-scoring against self-consistency is "a MathGAP win, inconclusive elsewhere", never "parity";
  - ProofWriter's code-produced "Unknown" answers are broken out separately;
  - "last-line probability" is used on the code-executed tasks;
  - oracle MuSiQue bars are labelled as headroom;
  - ranking scores are not called probabilities.
- **Still open, and stated as open in Section 7**:
  - E2-d: fresh "to match" and withheld-frame panels. The two-seed mean was adopted after seeing both development seeds. MedCalc is 1.9 points lower against E2-b on average;
  - E4: the frozen 4B at 8,192 tokens is in (REPORT 11.41): level with the hybrid on MathGAP, where it is still cut off on 21% of passages and could pass it, and Section 5.1 says so;
  - E5: a coverage guarantee;
  - E6: compute saved by early stopping;
  - E10: the held-out test.

  When these finish, the abstract, Table 1 and Figure 2 are the places to update.
- **E1 and B4 are in (REPORT 11.34).** The fit-selected MuSiQue system reaches 41.6% on the assessment half versus 48.8% for frozen 4B at 512 tokens. The primary same-size MuSiQue comparison is E1-d. B4 scores extracted 4B claims with two 0.8B adapters and ranks near chance. Its findings apply to that gate.
- **Table 1 has a CoT column** (B3-CoT, REPORT 11.33): the same 0.8B fine-tuned on gold step-by-step reasoning with the tuned model's budget, matched V100 result. The abstract and Section 5.1 say the pipeline beats it on all four formal tasks. To keep the main text within 8 pages, a few parenthetical numbers moved out of Section 7 (matched-coverage error rates, Learn-then-Test coverages at the 20% target, post-hoc gate AUROCs); they remain in REPORT 11.27–11.31.
- **Table 1 includes B5** (the formal-only pipeline, REPORT 11.29), the longer-budget frozen 0.8B, and the frozen 4B size benchmark. The B5 comparison combines whole-translation parse rejection with code-only execution. The E7 appendix gives the 2Wiki comparison with the matched 0.8B trained to write gold hops, including input-token cost and eligible errors.
- **Scoring is framed as weakest-element scoring, not two-seed cross-scoring (changed December 4, after review).** The title, abstract, contribution 2, the method's score definition, Section 5.2 and the Conclusion credit token probabilities on typed lines; cross-scoring is a tested variant. Table 2 has a Cross − Own column with intervals (from `experiments/10-unified/results/e3_pilot_intervals.json`): cross is worse on MathGAP, better on MuSiQue, and within 0.002 elsewhere.
- **E9 (representation × scope) is in Section 6.1 and Appendix F**, from `experiments/10-unified/results/e9_readout.json`. It is reported as two main effects, because the interaction is not clear.

## Before sending it anywhere

- **Check `references.bib` against each publisher's page.**
  - Entries marked "and others" have author lists that were not checked in full.
  - The Qwen3.5 entry cites the model cards.
- **No teammate results are included.** The E9 generator and J0–J7 judge artifacts are not in this repository.
- **The author block is anonymous**, as blind review requires. For a named copy, switch to `\usepackage[accepted]{icml2026}` or `[preprint]`, and replace the placeholder authors in `main.tex`.
