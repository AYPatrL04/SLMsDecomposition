"""Figures for the sample ICML paper (docs/sample_paper).

    PYTHONPATH=src .venv/bin/python docs/sample_paper/scripts/export_curves.py   # once, needs the run folders
    <python with matplotlib> docs/sample_paper/scripts/make_figures.py          # writes docs/sample_paper/figures/

Every number is taken from a results file or from docs/REPORT.md; the section or file is named next to it.
Palette: tegally2022-science subset (#2E84BC, #FDAE61, #A6751D, #666666, #BEBEBE), extended with a red for
self-review; categories keep one colour across all figures (see COLORS).
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matplotlib.pyplot as plt  # noqa: E402
import figstyle  # noqa: E402
from diagram import Diagram  # noqa: E402

OUT = HERE.parent / 'figures'
DATA = HERE.parent / 'data'
OUT.mkdir(exist_ok=True)

# One meaning per colour in every figure (palette: tegally2022-science, Science 2022).
COLORS = {
    'ours': '#2E84BC',        # trained pipeline / two-seed cross-scoring
    'ours_light': '#8CC0E3',  # the pipeline's own probability
    'sampling': '#F28E2B',    # self-consistency (sampling baselines)
    'review': '#C0392B',      # self-review and P(True)
    'verifier': '#A6751D',    # trained Yes/No verifiers
    'frozen': '#666666',      # frozen models, last-line / final-step probability
    'context': '#BEBEBE',     # chance, random, other context
    'taskspec': '#3B3B3B',    # task-specific translators
    'tuned': '#7B5EA7',       # the same 0.8B fine-tuned to answer whole questions (E4 B3)
}
VENUE = 'icml'


def save(fig, name):
    figstyle.report_missing_glyphs(fig)
    figstyle.save(fig, str(OUT / name), formats=('pdf', 'png'))
    plt.close(fig)
    print('wrote', name)


# --------------------------------------------------------------------------------------------
# Figure 1: the pipeline on a MathGAP-style example (the documented held-out wording failure)
# --------------------------------------------------------------------------------------------
def fig_pipeline():
    d = Diagram(6.75, 2.42, venue=VENUE, kinds={
        'model': (COLORS['ours'], None),
        'code': ('#7A7A7A', '#F3F3F1'),
        'check': ('#E5761C', None),
        'input': ('#B5B5B5', '#FFFFFF'),
    })
    ink, mute, red = '#1A1A1A', '#6B6B6B', '#C0392B'
    H = d.H
    # Column geometry (inches)
    x_in, w_in = 0.05, 1.55
    x_tr, w_tr = 1.78, 1.12
    x_gr, w_gr = 3.08, 1.02
    x_ex, w_ex = 4.28, 1.02
    x_ga, w_ga = 5.48, 1.22
    y0, h0 = 0.42, 1.68

    # Input passage
    d.box(x_in, y0, w_in, h0, 'input')
    d.text(x_in + 0.07, y0 + h0 - 0.1, 'Input passage', size=6.5, weight='bold', ha='left')
    lines = [('S1', 'Ava has 12 apples.'),
             ('S2', 'Mia would need 3 more apples'),
             ('', 'to match Ava.'),
             ('S3', 'Leo has 5 apples more than Mia.'),
             ('Q', 'How many apples does Leo have'),
             ('', 'more than Ava?')]
    for i, (tag, s) in enumerate(lines):
        y = y0 + h0 - 0.32 - i * 0.19
        if tag:
            d.text(x_in + 0.07, y, tag, size=5.2, weight='bold', ha='left', color=mute)
        d.text(x_in + 0.27, y, s, size=5.2, ha='left', color=red if tag == 'S2' or (not tag and i == 2) else ink)
    d.text(x_in + w_in / 2, y0 + 0.1, 'held-out wording in red', size=4.8, color=red)

    # Translator
    tr = d.box(x_tr, y0, w_tr, h0, 'model')
    d.text(x_tr + w_tr / 2, y0 + h0 - 0.1, 'Translate', size=6.5, weight='bold')
    d.text(x_tr + w_tr / 2, y0 + h0 - 0.23, '0.8B + LoRA, per sentence', size=4.8, color=mute)
    tl = [('S1', 'Ava has 12 apples.', ink),
          ('S2', 'Mia has 3 apples', red),
          ('', 'more than Ava.', red),
          ('S3', 'Leo has 5 apples', ink),
          ('', 'more than Mia.', ink),
          ('Q', 'How many ... Leo', ink),
          ('', 'more than Ava?', ink)]
    for i, (tag, s, c) in enumerate(tl):
        y = y0 + h0 - 0.4 - i * 0.16
        if tag:
            d.text(x_tr + 0.06, y, tag, size=4.8, weight='bold', ha='left', color=mute)
        d.text(x_tr + 0.22, y, s, size=4.8, ha='left', color=c, mono=True)
    d.text(x_tr + w_tr / 2, y0 + 0.1, 'sign flipped ("fewer" read as "more")', size=4.4, color=red)

    # Graph builder (code)
    gr = d.box(x_gr, y0, w_gr, h0, 'code')
    d.text(x_gr + w_gr / 2, y0 + h0 - 0.1, 'Build graph', size=6.5, weight='bold')
    d.text(x_gr + w_gr / 2, y0 + h0 - 0.23, 'code; structural checks', size=4.8, color=mute)
    # tiny DAG
    nodes = {'Ava': (x_gr + 0.25, y0 + 1.0), 'Mia': (x_gr + 0.51, y0 + 0.73), 'Leo': (x_gr + 0.77, y0 + 1.0),
             'Q': (x_gr + 0.51, y0 + 0.42)}
    for a, b in [('Ava', 'Mia'), ('Mia', 'Leo'), ('Leo', 'Q'), ('Ava', 'Q')]:
        (xa, ya), (xb, yb) = nodes[a], nodes[b]
        d.arrow([(xa, ya - 0.06 if ya > yb else ya), (xb, yb + 0.06 if ya > yb else yb)], lw=0.5, scale=4)
    for k, (x, y) in nodes.items():
        c = red if k == 'Mia' else ink
        d.ax.add_patch(plt.Circle((x, y), 0.065, fc='white', ec=c, lw=0.6, zorder=5))
        d.text(x, y, k, size=4.3, color=c)
    d.text(x_gr + w_gr / 2, y0 + 0.17, 'each step keeps its\nsource sentence', size=4.6, color=mute)

    # Execute
    ex = d.box(x_ex, y0, w_ex, h0, 'code')
    d.text(x_ex + w_ex / 2, y0 + h0 - 0.1, 'Execute', size=6.5, weight='bold')
    d.text(x_ex + w_ex / 2, y0 + h0 - 0.23, 'code for formal steps', size=4.8, color=mute)
    steps = ['Ava = 12', 'Mia = 12 + 3 = 15', 'Leo = 15 + 5 = 20', 'answer = 20 - 12 = 8']
    for i, s in enumerate(steps):
        d.text(x_ex + 0.07, y0 + h0 - 0.45 - i * 0.18, s, size=4.8, ha='left', mono=True,
               color=red if i in (1, 3) else ink)
    d.text(x_ex + w_ex / 2, y0 + 0.36, 'gold: Mia = 9, answer = 2', size=4.6, color=mute)
    d.text(x_ex + w_ex / 2, y0 + 0.16, 'reading hops: 0.8B step\nsolver (MuSiQue)', size=4.6, color=mute)

    # Gate and explain
    ga = d.box(x_ga, y0, w_ga, h0, 'check')
    d.text(x_ga + w_ga / 2, y0 + h0 - 0.1, 'Score, gate, point', size=6.5, weight='bold')
    d.text(x_ga + w_ga / 2, y0 + h0 - 0.23, 'peer 0.8B adapter (seed 2)', size=4.8, color=mute)
    gl = ['score every line and step', 'with both adapters;',
          'rank answer by weakest', 'line x weakest step', '',
          'below threshold: abstain', 'and return the weakest', 'element as the explanation:']
    for i, s in enumerate(gl):
        d.text(x_ga + 0.07, y0 + h0 - 0.42 - i * 0.135, s, size=4.7, ha='left')
    d.text(x_ga + w_ga / 2, y0 + 0.13, 'flag S2 (weakest line)', size=5.2, weight='bold', color=red)

    for a, b in [((x_in + w_in, y0 + h0 / 2), (x_tr, y0 + h0 / 2)),
                 ((x_tr + w_tr, y0 + h0 / 2), (x_gr, y0 + h0 / 2)),
                 ((x_gr + w_gr, y0 + h0 / 2), (x_ex, y0 + h0 / 2)),
                 ((x_ex + w_ex, y0 + h0 / 2), (x_ga, y0 + h0 / 2))]:
        d.arrow([a, b])
    # side channel: per-line scores feed the gate
    yb = y0 - 0.1
    d.arrow([(x_tr + w_tr / 2, y0), (x_tr + w_tr / 2, yb), (x_ga + w_ga / 2, yb), (x_ga + w_ga / 2, y0)],
            color='#E5761C', dashed=True)
    d.text((x_tr + x_ga + w_ga) / 2, yb - 0.08, 'per-line token probabilities (own and peer) go to the gate', size=4.8,
           color='#B35A12')
    d.legend([('model', 'trained 0.8B model call'), ('code', 'deterministic code'),
              ('check', 'scoring and gate')], y=H - 0.14, x=0.08, size=5.3)
    d.save(str(OUT / 'fig1_pipeline'))
    print('wrote fig1_pipeline')


# --------------------------------------------------------------------------------------------
# Figure 2: accuracy (dev) and the MuSiQue gap
# --------------------------------------------------------------------------------------------
def fig_accuracy():
    w, h = figstyle.setup(VENUE, width='double', height_mm=52, palette=list(COLORS.values()))
    fig, (a, b) = plt.subplots(1, 2, figsize=(w, h), layout='constrained', width_ratios=[1.65, 1])
    tasks = ['MathGAP', 'CLUTRR', 'ProofWriter', 'MedCalc', 'MuSiQue']
    # REPORT 11.30 (E4, 2,048 output tokens on MathGAP and ProofWriter) and 11.25 (512 tokens on the other three);
    # best of direct / reasoning-first. U1 from 11.24, same V100 panels.
    frozen = [0.6, 8.8, 53.9, 16.2, 20.4]
    # REPORT 11.27 (E4 B3: the same 0.8B fine-tuned on whole questions with U1's update budget; no MuSiQue arm yet).
    tuned = [26.0, 63.3, 89.2, 15.7, np.nan]
    u1 = [54.8, 67.3, 96.6, 71.4, 34.6]
    taskspec = [84.3, 66.4, 98.8, 73.4, np.nan]
    x = np.arange(len(tasks))
    bw = 0.2
    a.bar(x - 1.5 * bw, frozen, bw, color=COLORS['frozen'], label='frozen 0.8B, whole question')
    a.bar(x - 0.5 * bw, tuned, bw, color=COLORS['tuned'], label='0.8B fine-tuned on whole questions')
    a.bar(x + 0.5 * bw, u1, bw, color=COLORS['ours'], label='unified 0.8B pipeline (one translator)')
    a.bar(x + 1.5 * bw, taskspec, bw, color=COLORS['context'], label='task-specific 0.8B translators')
    # REPORT 11.41 (E4 B2): frozen 4B CoT, same V100 panels, 2,048 output tokens with the 1,337 cut-off answers rerun
    # at 8,192 (e4-frozen-4b-cot8k-spliced; still cut off on 21% of MathGAP and 11% of CLUTRR items). MuSiQue was 46.0
    # at 512 tokens.
    frozen4b = [54.9, 46.9, 72.8, 61.9, 57.0]
    a.scatter(x - 1.5 * bw, frozen4b, marker='D', s=12, color='black', zorder=5,
              label='frozen 4B, CoT (8,192 tokens)')
    for xi, v in zip(x - 1.5 * bw, frozen):
        a.text(xi, v + 1.5, f'{v:.0f}' if v >= 1 else '0', ha='center', va='bottom', fontsize=5, color=COLORS['frozen'])
    for xi, v in zip(x - 0.5 * bw, tuned):
        if not np.isnan(v):
            a.text(xi, v + 1.5, f'{v:.0f}', ha='center', va='bottom', fontsize=5, color=COLORS['tuned'])
    for xi, v in zip(x + 0.5 * bw, u1):
        a.text(xi, v + 1.5, f'{v:.0f}', ha='center', va='bottom', fontsize=5, color=figstyle.shade(COLORS['ours'], 0.3))
    a.text(0 - 1.5 * bw, 7, '†', ha='center', va='bottom', fontsize=6.5)
    a.set_xticks(x, tasks)
    a.set_ylabel('accuracy (%)')
    a.set_ylim(0, 128)
    a.set_yticks([0, 20, 40, 60, 80, 100])
    a.legend(loc='upper center', bbox_to_anchor=(0.5, 1.03), ncol=2, fontsize=5.6, handlelength=1.2,
             columnspacing=0.8)

    # (b) MuSiQue: REPORT 11.23, V100 controls on 500 dev questions (exact match).
    labels = ['frozen 0.8B\n(reasoning)', 'unified\npipeline', '+ gold\ndecomposition', '+ gold bridge\nanswers',
              '+ support\nguaranteed']
    vals = [20.2, 38.8, 44.4, 56.2, 57.2]
    cols = [COLORS['frozen'], COLORS['ours'], COLORS['ours_light'], COLORS['ours_light'], COLORS['ours_light']]
    hatches = ['', '', '//////', '//////', '//////']
    bars = b.bar(np.arange(5), vals, 0.62, color=cols, edgecolor='white', linewidth=0)
    for bar, ht in zip(bars, hatches):
        bar.set_hatch(ht)
        bar.set_edgecolor('white')
    b.axhline(57.0, color='black', lw=0.7, ls=(0, (3, 2)))
    b.text(-0.4, 58.2, 'frozen 4B, 8,192 tokens (57.0)', fontsize=5.5, ha='left')
    b.axhline(46.0, color='#777777', lw=0.6, ls=(0, (1, 2)))
    b.text(-0.4, 47.2, '512 tokens (46.0)', fontsize=5.3, ha='left', color='#555555')
    for i, v in enumerate(vals):
        if i == 2:
            b.text(i, v - 1.5, f'{v:.1f}', ha='center', va='top', fontsize=5.5)
        else:
            b.text(i, v + 1.2, f'{v:.1f}', ha='center', va='bottom', fontsize=5.5)
    b.set_xticks(np.arange(5), labels, fontsize=5.4)
    b.set_ylabel('MuSiQue exact match (%)')
    b.set_ylim(0, 64)
    b.text(3, 3, 'oracle controls', ha='center', fontsize=5.3, color='#333333')
    figstyle.panel_labels(fig, [a, b], venue=VENUE)
    save(fig, 'fig2_accuracy')


# --------------------------------------------------------------------------------------------
# Figure 3: localization and ranking on pre-registered fresh data (with dev context)
# --------------------------------------------------------------------------------------------
def fig_localization():
    w, h = figstyle.setup(VENUE, width='double', height_mm=50, palette=list(COLORS.values()))
    fig, (a, b) = plt.subplots(1, 2, figsize=(w, h), layout='constrained', width_ratios=[1.45, 1])
    # (a) pointing: the weakest element on a wrong answer's path is the wrong one.
    # Pre-registered: REPORT 11.16 (HR1, CLUTRR fresh set 6) and 11.21 (HB4, MathGAP B1).
    # Dev: E3 pilot comparison.json (cross-scoring, assessment half), all-theory rule for ProofWriter (11.25).
    rows = [('CLUTRR, fresh set 6', 60.0, 14.0, 141, True),
            ('MathGAP, B1 fresh', 40.5, 3.4, 200, True),
            ('MathGAP (dev)', 42.9, 5.9, 147, False),
            ('ProofWriter (dev)', 84.4, 13.4, 45, False),
            ('MedCalc (dev)', 70.4, 33.7, 54, False)]
    y = np.arange(len(rows))[::-1]
    for yi, (lab, hit, ch, n, pre) in zip(y, rows):
        a.plot([ch, hit], [yi, yi], color='#9A9A9A', lw=0.8, zorder=1)
        a.scatter(ch, yi, s=16, color=COLORS['context'], edgecolor='#7A7A7A', linewidth=0.4, zorder=2)
        a.scatter(hit, yi, s=22, color=COLORS['ours'], marker='o' if pre else 's',
                  edgecolor='black' if pre else 'none', linewidth=0.5, zorder=3)
        a.text(hit + 2.5, yi, f'{hit:.1f}%  (n = {n})', va='center', fontsize=5.6)
    a.set_yticks(y, [r[0] for r in rows])
    a.set_xlim(0, 112)
    a.set_xlabel('wrong answers whose weakest element is the wrong one (%)')
    a.axhline(2.5, color='#DDDDDD', lw=0.6)
    a.text(111, 4.45, 'pre-registered', fontsize=5.6, ha='right', weight='bold')
    a.text(111, 2.15, 'development', fontsize=5.6, ha='right', color='#555555')
    a.scatter([], [], s=16, color=COLORS['context'], edgecolor='#7A7A7A', linewidth=0.4, label='chance')
    a.scatter([], [], s=22, color=COLORS['ours'], edgecolor='black', linewidth=0.5, label='weakest element')
    a.legend(loc='center right', bbox_to_anchor=(1.0, 0.75), fontsize=5.6, handletextpad=0.2)

    # (b) B1 ranking error: verify_b1.json, coverage block.
    names = ['random order', 'final step\n(trained 0.8B)', 'weakest step x line\n(frozen 2B solver)',
             'weakest step x line\n(trained 4B solver)', 'weakest step x line\n(trained 0.8B solver)']
    b1 = json.load(open(HERE.parents[2] / 'experiments/8-b1-translated/results/verify_b1.json'))['coverage']
    vals = [b1['P x P_other']['random'], b1['final step']['aurc'], b1['2b-F P x P_other']['aurc'],
            b1['4b-T P x P_other']['aurc'], b1['P x P_other']['aurc']]
    cols = [COLORS['context'], COLORS['frozen'], COLORS['frozen'], COLORS['ours_light'], COLORS['ours']]
    yy = np.arange(len(vals))[::-1]
    b.barh(yy, vals, 0.6, color=cols)
    for yi, v in zip(yy, vals):
        b.text(v + 0.006, yi, f'{v:.3f}', va='center', fontsize=5.6)
    b.set_yticks(yy, names, fontsize=5.6)
    b.set_xlim(0, 0.37)
    b.set_xlabel('AURC (lower is better)')
    figstyle.panel_labels(fig, [a, b], venue=VENUE)
    save(fig, 'fig3_localization')


# --------------------------------------------------------------------------------------------
# Figure 4: which check separates real errors (boundary AUROC, dev)
# --------------------------------------------------------------------------------------------
def fig_checks():
    w, h = figstyle.setup(VENUE, width='single', height_mm=56, palette=list(COLORS.values()))
    fig, ax = plt.subplots(figsize=(w, h), layout='constrained')
    root = HERE.parents[2] / 'runs/v100'
    tasks = [('quantity', 'MathGAP', 'translation'), ('kinship', 'CLUTRR', 'translation'),
             ('rules', 'ProofWriter', 'translation'), ('calculator', 'MedCalc', 'translation'),
             ('hops', 'MuSiQue reads', 'step')]
    methods = [('self_review', 'self-review', COLORS['review'], 'v'),
               ('verifier', 'Yes/No verifier (synthetic)', COLORS['verifier'], 's'),
               ('verifier_real', 'Yes/No verifier (real errors)', COLORS['verifier'], 'D'),
               ('own', 'own probability', COLORS['ours_light'], 'o'),
               ('cross', 'two-seed cross-scoring', COLORS['ours'], 'o')]
    data = {}
    for key, name, boundary in tasks:
        p = root / f'e3-u1-{key}-pilot-1/out/uncertainty/comparison.json'
        bd = json.load(open(p))['scores'][key]['boundary'][boundary]
        data[name] = {m: bd[m]['auroc'] for m, *_ in methods}
        data[name]['n'] = bd['cross']['n']
    json.dump(data, open(DATA / 'boundary_auroc.json', 'w'), indent=1)
    y = np.arange(len(tasks))[::-1]
    for (m, lab, c, mk) in methods:
        xs = [data[t[1]][m] for t in tasks]
        filled = m != 'verifier_real'
        ax.scatter(xs, y, s=20 if m == 'cross' else 14, marker=mk, label=lab,
                   facecolor=c if filled else 'white', edgecolor=c, linewidth=0.7, zorder=3)
    for yi, t in zip(y, tasks):
        vals = [data[t[1]][m] for m, *_ in methods]
        ax.plot([min(vals), max(vals)], [yi, yi], color='#DDDDDD', lw=0.8, zorder=1)
    ax.axvline(0.5, color='#999999', lw=0.6, ls=(0, (3, 2)))
    ax.set_yticks(y, [f"{t[1]}\n(n = {data[t[1]]['n']:,})" for t in tasks], fontsize=6)
    ax.set_xlim(0.3, 1.0)
    ax.set_ylim(-0.5, len(tasks) - 0.5 + 0.95)
    ax.set_xlabel('AUROC for a wrong line or read (dev)')
    ax.legend(loc='upper left', ncol=2, fontsize=5.3, handletextpad=0.1, columnspacing=0.6, borderaxespad=0.1)
    save(fig, 'fig4_checks')


# --------------------------------------------------------------------------------------------
# Figure 5: risk-coverage curves (dev, E3 on the final version, seed 17; export_curves.py --final-version)
# --------------------------------------------------------------------------------------------
def fig_risk_coverage():
    rc = json.load(open(DATA / 'risk_coverage_final.json'))
    w, h = figstyle.setup(VENUE, width='double', height_mm=46, palette=list(COLORS.values()))
    fig, axes = plt.subplots(1, 4, figsize=(w, h), layout='constrained')
    panels = [('quantity', 'MathGAP (n = 384)', 'cross'), ('kinship', 'CLUTRR (n = 360)', 'cross'),
              ('calculator', 'MedCalc (n = 219)', 'cross'), ('hops', 'MuSiQue (n = 200)', 'cross')]
    style = {'final': (COLORS['frozen'], (0, (3, 1.5)), 'last-line / final-step prob.'),
             'own': (COLORS['ours_light'], '-', 'own probability'),
             'cross': (COLORS['ours'], '-', 'cross-scoring'),
             'self_consistency': (COLORS['sampling'], '-', 'self-consistency (8 samples)'),
             'p_true': (COLORS['review'], (0, (1, 1)), 'P(True)')}
    for ax, (task, title, ours) in zip(axes, panels):
        cur = rc[task]['curves']
        for m in ['p_true', 'final', 'self_consistency', 'own', ours]:
            c, ls, lab = style['cross' if m == ours else m]
            ax.plot(np.array(cur[m]['coverage']) * 100, np.array(cur[m]['risk']) * 100, color=c, ls=ls,
                    lw=1.1 if m == ours else 0.8, label=lab, zorder=4 if m == ours else 3)
        ax.set_title(f'({"abcd"[panels.index((task, title, ours))]}) {title}', fontsize=6.5)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, None)
        ax.set_xlabel('coverage (%)')
    axes[0].set_ylabel('error on answered (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    order = [4, 3, 2, 1, 0]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc='outside upper center', ncol=5,
               fontsize=5.6, handlelength=1.8)
    save(fig, 'fig5_risk_coverage')


# --------------------------------------------------------------------------------------------
# Figure 6: the MathGAP held-out wording (sentence-level audit, dev)
# --------------------------------------------------------------------------------------------
def fig_wording():
    w, h = figstyle.setup(VENUE, width='single', height_mm=72, palette=list(COLORS.values()))
    fig, ax = plt.subplots(figsize=(w, h), layout='constrained')
    # REPORT 11.32 (E2-d seed 2: runs/a6000/e2-polarity-s2-1/out/wording_audit.json; frames pooled 97.4%).
    # REPORT 11.25 ("Why MathGAP fails"; E2-a table) and 11.28 (E2-d): sentence accuracy on the held-out
    # "X would need N more to match Y" construction, on three new frames held out of E2-d's training
    # (pooled, 1,219 clauses; runs/a6000/e2-polarity-s17-1/out/wording_audit.json, polarity-* runs),
    # and passage accuracy on wording F1. E2-a was not scored on the new frames.
    names = ['task-specific', 'first version\n(shared, rank 16)', 'shared, rank 32,\n2 epochs', 'action fields,\nsign by code',
             'final: rank 32 +\nreworded sentences', 'final, second seed']
    match = [89, 32, 7, 0, 99.8, 99.8]
    frames = [73.1, 38.4, 3.0, None, 98.4, 97.4]
    f1 = [83.8, 37.5, 23.1, 9.4, 99.1, 93.4]
    y = np.arange(len(names))[::-1] * 1.25
    bw = 0.3
    ax.barh(y + bw, match, bw, color=COLORS['review'], label='"would need N more to match" (held out)')
    ax.barh(y, [v if v is not None else 0 for v in frames], bw, color='#E8A09A', label='three new frames (held out)')
    ax.barh(y - bw, f1, bw, color=COLORS['ours'], label='passage accuracy, loose wording F1')
    fmt = lambda v: f'{v:g}%'
    for yi, m, fr, f in zip(y, match, frames, f1):
        ax.text(m + 1.5, yi + bw, fmt(m), va='center', fontsize=5.4)
        ax.text((fr or 0) + 1.5, yi, fmt(fr) if fr is not None else 'not scored', va='center', fontsize=5.4,
                color='#000000' if fr is not None else '#777777')
        ax.text(f + 1.5, yi - bw, fmt(f), va='center', fontsize=5.4)
    ax.axvline(100, color='#999999', lw=0.6, ls=(0, (3, 2)))
    ax.set_yticks(y, names, fontsize=6)
    ax.set_xlim(0, 116)
    ax.set_ylim(y[-1] - 0.6, y[0] + 0.6)
    ax.set_xlabel('accuracy (%), MathGAP dev')
    fig.legend(*ax.get_legend_handles_labels(), loc='outside upper center', fontsize=5.4, ncol=1)
    save(fig, 'fig6_wording')


# --------------------------------------------------------------------------------------------
# Figure 7 (appendix): sampling only where unsure, CLUTRR fresh set 6 (pre-registered)
# --------------------------------------------------------------------------------------------
def fig_cascade():
    w, h = figstyle.setup(VENUE, width='single', height_mm=50, palette=list(COLORS.values()))
    fig, ax = plt.subplots(figsize=(w, h), layout='constrained')
    # REPORT 11.16, "Every arm": accuracy at full coverage and translator generations per story.
    neural = {'greedy pair': (17.0, 86.7), 'N4': (85.0, 92.1), 'N8': (152.9, 92.2), 'N16': (288.8, 92.7)}
    rules = {'greedy pair': (3.2, 93.2), 'N4': (15.8, 94.7), 'N8': (28.4, 94.9), 'N16': (53.6, 95.1)}
    for d_, c, lab in [(neural, COLORS['frozen'], 'sample every sentence'),
                       (rules, COLORS['context'], 'rules first, then sample')]:
        xs, ys = zip(*d_.values())
        ax.plot(xs, ys, color=c, lw=0.8, marker='o', ms=3, label=lab)
        for k, (x_, y_) in d_.items():
            ax.text(x_ * 1.08, y_ - 0.55, k, fontsize=5.2, color='#444444')
    ax.scatter([67.8], [92.6], s=30, marker='*', color=COLORS['ours'], zorder=5, label='cascade (sample only unsure)')
    ax.scatter([13.9], [94.9], s=30, marker='*', color=COLORS['ours'], edgecolor='black', linewidth=0.4, zorder=5,
               label='rules first, then cascade')
    ax.set_xscale('log')
    ax.set_xlabel('translator generations per story (log)')
    ax.set_ylabel('accuracy (%), 1,800 fresh stories')
    ax.set_ylim(85.5, 96.5)
    ax.legend(loc='lower right', fontsize=5.3)
    save(fig, 'fig7_cascade')


# --------------------------------------------------------------------------------------------
# Figure 8 (appendix): B1 by panel (pre-registered)
# --------------------------------------------------------------------------------------------
def fig_b1_panels():
    b1 = json.load(open(HERE.parents[2] / 'experiments/8-b1-translated/results/verify_b1.json'))['by_panel']
    w, h = figstyle.setup(VENUE, width='single', height_mm=44, palette=list(COLORS.values()))
    fig, ax = plt.subplots(figsize=(w, h), layout='constrained')
    panels = ['D16-F1-test', 'D16-F2-test', 'D32-F1-test', 'D32-F2-test']
    arms = [('2b-F', 'frozen 2B solver', COLORS['frozen']), ('0.8b-T', 'trained 0.8B solver', COLORS['ours']),
            ('4b-T', 'trained 4B solver', COLORS['ours_light'])]
    x = np.arange(len(panels))
    for i, (k, lab, c) in enumerate(arms):
        vals = [b1[p][k] * 100 for p in panels]
        ax.bar(x + (i - 1) * 0.26, vals, 0.26, color=c, label=lab)
    ax.set_xticks(x, [p.replace('-test', '').replace('-', ' ') for p in panels])
    ax.set_ylabel('accuracy (%)')
    ax.set_ylim(0, 100)
    ax.legend(loc='upper right', fontsize=5.5, ncol=1)
    save(fig, 'fig8_b1_panels')


if __name__ == '__main__':
    fig_pipeline()
    fig_accuracy()
    fig_localization()
    fig_checks()
    fig_risk_coverage()
    fig_wording()
    fig_cascade()
    fig_b1_panels()
