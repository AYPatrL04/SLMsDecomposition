# Phase 2 wording tiers and the T1a sentence-level test

Data for Phase 2 of the [experiment plan](../../docs/LEARNED_PIPELINE_EXPERIMENT_PLAN.md) (Sections 13.6 and 13.13). `python -m slm_decomposition.fuzzy` regenerates every file deterministically. [`manifest.json`](manifest.json) records each file's size, strata and the SHA-256 of its decompressed JSON, and `tests/test_fuzzy.py` checks them.

## Tiers

Each case is a two-chain MathGAP case from the ladder generator, rendered three ways. Every sentence keeps its gold canonical statements, so translation is scored per sentence.

| Tier | Wording | Example |
|---|---|---|
| F0 | Current templates, one statement per line | `Ryan has 19 clocks less than Christopher.` |
| F1 | 17 relation and 5 amount constructions, numbers as words (25%), shuffled, one paragraph | `Joshua's clocks are exceeded by Jackson's by 14.` |
| F2 | F1 plus pronouns, two facts in one sentence, filler and distractor sentences, implicit units, chain order partly kept | `His clocks are exceeded by Chloe's by eighteen.` |

- **Held-out wording:** `to_match` ("would need 7 more mugs to match", which says "more" for the person with fewer), `lacks`, `surplus`, the amount form `total` and the question form `q_short` never appear in training. They do appear in the panels and the sentence test.
- **Distractors:** amounts in another unit, such as `Jackson also has 6 rugs.`. They are translated like any other fact, and the solver ignores them.
- **Fillers:** sentences with no amount. Their gold translation is `None`.
- **Pronouns:** a pronoun stands only for a person who is the only one of that gender named in the previous sentence. Avery, Harper and Logan never become pronouns.

## Files

| File | Contents |
|---|---|
| `{D8,D16,D32}-{F0,F1,F2}-dev.inputs.json.gz` | Development panels: ID, document and question. D8 and D16 have 128 cases, D32 has 64. The three tiers of a panel share the same cases in the same order, for paired comparisons |
| `{...}.references.json.gz` | The answer and chains as in the ladder references, plus the tier, the canonical case, each sentence's gold statements, construction, tags and stratum, and the question's canonical form |
| `sentences.inputs.json.gz` | The T1a sentence-level test: 18,600 items. Each is one sentence with up to three earlier sentences as context, or one question |
| `sentences.references.json.gz` | Gold statements, stratum, construction and tags for each item |
| `train.json.gz` | 1,024 training passages from short chains (1–4 updates per operand; F0 10%, F1 40%, F2 50%). They give 8,814 translation examples, one per sentence plus one per question |

**Sentence-test strata.** There are 62 strata of exactly 300 items each: every construction in each tier, the F2 discourse features, and the seven question forms. A sentence's stratum is its first tag in this order: filler, distractor, two facts, pronoun, implicit unit, numbers as words. Otherwise it is its construction. The items come from fresh D8 cases (1,650 drawn) rendered in every tier.

**Disjointness.** No case shares either duplicate key (as in `panels.signatures`) with the study data, the training parents, any ladder panel, or another Phase 2 file.

**Scoring.** `fuzzy.sentence_correct` compares statements without regard to their order or orientation, so "Ava has 7 more than Logan" equals "Logan has 7 fewer than Ava", and "less" equals "fewer". `fuzzy.error_type` labels each wrong sentence as one of: malformed, dropped, invented, direction, subject swap, wrong number, wrong name, unit, or other.
