# Sample paper (ICML 2026 format)

A draft paper built from the evidence in [../REPORT.md](../REPORT.md) as of December 5, 2026, 3:45 pm (Sections 11.27–11.36 included, with E7's second answering seed; every number re-checked against the results files; E7, 2WikiMultiHopQA, is in Appendix G). It follows the official ICML 2026 style kit, in blind-review mode with anonymous authors. The main text (through the Conclusion) ends in the right column of page 8 (the limit is 8), followed by the impact statement, references and the appendix.

## Files

| Path | What it is |
|---|---|
| `main.pdf` | The compiled paper (12 pages) |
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
<python with matplotlib> docs/sample_paper/scripts/make_figures.py
```

## Where each figure's numbers come from

| Figure in the PDF | File | Source |
|---|---|---|
| 1 Pipeline | `fig1_pipeline` | Illustrative example. The failure it shows (the held-out "would need N more to match" read as "more than") is the documented one from REPORT 11.25 |
| 2 Accuracy | `fig2_accuracy` | REPORT 11.24 (U1, task-specific), 11.25 and 11.30 (E4 frozen 0.8B; 2,048 tokens on MathGAP and ProofWriter), 11.27 (E4 B3, whole-question fine-tunes) and 11.31 (frozen 4B at 2,048 tokens; the 512-token 46.0% is the dotted line in panel b); 11.23 (MuSiQue controls) |
| 3 Which check | `fig4_checks` | `runs/v100/e3-u1-*-pilot-1/out/uncertainty/comparison.json`, `boundary` block |
| 4 Risk–coverage | `fig5_risk_coverage` | `data/risk_coverage.json` (AURCs match REPORT 11.25's E3 table exactly) |
| 5 Localization | `fig3_localization` | REPORT 11.16 (HR1); `experiments/8-b1-translated/results/verify_b1.json`; E3 comparison files (dev pointing) |
| 6 Wording | `fig6_wording` | REPORT 11.25 (MathGAP wording audit, E2-a table), 11.28 (E2-d seed 17; held-out frames pooled from `runs/a6000/e2-polarity-s17-1/out/wording_audit.json`) and 11.32 (seed 2, from `runs/a6000/e2-polarity-s2-1/out/wording_audit.json`) |
| 7 Cascade (appendix) | `fig7_cascade` | REPORT 11.16, "Every arm" |
| 8 B1 by panel (appendix) | `fig8_b1_panels` | `verify_b1.json`, `by_panel` |

LaTeX numbers the figures by where they float, so the figure numbers in the PDF differ from the file names.

## What the draft claims, and what it does not

- **Claims rest only on the two pre-registered studies**: CLUTRR fresh set 6 and MathGAP B1 (Table 3). Every other number is labelled as development data (superscript "dev").
- **The draft follows the wording rules in [../PAPER_OUTLINE.md](../PAPER_OUTLINE.md), Section 8**:
  - cross-scoring against self-consistency is "a MathGAP win, inconclusive elsewhere", never "parity";
  - ProofWriter's code-produced "Unknown" answers are broken out separately;
  - "last-line probability" is used on the code-executed tasks;
  - oracle MuSiQue bars are labelled as headroom;
  - ranking scores are not called probabilities.
- **Still open, and stated as open in Section 7**:
  - E2-d: fresh "to match" panels, and the decision on its pre-set rule (both E2-d seeds and both E2-b seeds are in Section 6.1 and Appendix E; seed for seed each E2-d seed misses the 2-point limit on one task, while over two seeds each every task is within it, MedCalc −1.9);
  - E4: the frozen 4B at 8,192 tokens on its 1,337 cut-off questions (running; until then MathGAP and CLUTRR against the 4B are open, and Section 5.1 says so);
  - E5: a coverage guarantee;
  - E6: compute saved by early stopping;
  - E10: the held-out test.

  When these finish, the abstract, Table 1 and Figure 2 are the places to update.
- **E1 and B4 are in (REPORT 11.34).** Section 5.1 gives E1's result (no MuSiQue lever closes the gap; 41.6% against the 4B's 48.8% at 512 tokens), so the paper follows `PAPER_OUTLINE.md` Fallback A. Related Work and Section 7 give B4: the post-hoc claim gate over the 4B's reasoning ranks near chance.
- **Table 1 has a CoT column** (B3-CoT, REPORT 11.33): the same 0.8B fine-tuned on gold step-by-step reasoning with the tuned model's budget, matched V100 result. The abstract and Section 5.1 say the pipeline beats it on all four formal tasks. To keep the main text within 8 pages, a few parenthetical numbers moved out of Section 7 (matched-coverage error rates, Learn-then-Test coverages at the 20% target, post-hoc gate AUROCs); they remain in REPORT 11.27–11.31.
- **Table 1 includes B5** (the formal-only pipeline, REPORT 11.29) as the "Formal" column, the frozen 0.8B at 2,048 tokens on MathGAP and ProofWriter (11.30), and the frozen 4B at 2,048 tokens as the "4B" column (11.31). The task-specific translators moved from Table 1 to Figure 2 only. Section 5.1 says B5 does not isolate the learned fallback (11.31 reread), and Section 7 reports the matched-coverage comparison with B5's abstention. E7's V100 controls (11.30) are not in the paper, which does not yet report E7.
- **Scoring is framed as weakest-element scoring, not two-seed cross-scoring (changed December 4, after review).** The title, abstract, contribution 2, the method's score definition, Section 5.2 and the Conclusion credit token probabilities on typed lines; cross-scoring is a tested variant. Table 2 has a Cross − Own column with intervals (from `experiments/10-unified/results/e3_pilot_intervals.json`): cross is worse on MathGAP, better on MuSiQue, and within 0.002 elsewhere.
- **E9 (representation × scope) is in Section 6.1 and Appendix F**, from `experiments/10-unified/results/e9_readout.json`. It is reported as two main effects, because the interaction is not clear.
- **The CLUTRR pre-registered study pools a 0.8B and a 4B translator.** The paper says so, and notes that B1 is the purely sub-1B result.

## Before sending it anywhere

- **Check `references.bib` against each publisher's page.**
  - Entries marked "and others" have author lists that were not checked in full.
  - The CGRiC entry has only the first author's surname, from its proceedings URL.
  - The Qwen3.5 entry cites the model cards.
- **No teammate results are included.** The E9 generator and J0–J7 judge artifacts are not in this repository.
- **The author block is anonymous**, as blind review requires. For a named copy, switch to `\usepackage[accepted]{icml2026}` or `[preprint]`, and replace the placeholder authors in `main.tex`.
