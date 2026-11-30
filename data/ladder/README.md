# Component-ladder panels

Fresh evaluation panels for the [learned-pipeline experiment plan](../../docs/LEARNED_PIPELINE_EXPERIMENT_PLAN.md). `python -m slm_decomposition.panels` regenerates them deterministically from fixed seeds. [`manifest.json`](manifest.json) records each panel's size, answer-sign counts, maximum quantity, and the SHA-256 of its decompressed JSON. `tests/test_ladder.py` checks those hashes, the symbolic answers, the oracle routes, and disjointness on every run.

| Panel | Updates per operand | Development | Confirmation | Purpose |
|---|---|---:|---:|---|
| D8 | (8, 8) | 128 | 512 | Depth of the original study |
| D16 | (16, 16) | 128 | 512 | Twice that depth |
| D32 | (32, 32) | 64 | 256 | Four times that depth; uses the extended name pool |
| U16a | (4, 12) | 64 | 256 | Unequal branches, 16 updates in total |
| U16b | (2, 14) | 64 | 256 | Strongly unequal branches |
| D16n | (16, 16) | 64 | — | Development control: D16 drawn from the extended name pool |

**Grammar.** Each document has the same form as the [study panel](../README.md):
- two independent chains, each with one directly stated amount and signed comparison statements;
- each comparison worded with "more", "less" or "fewer", in a random orientation;
- all statements shuffled;
- a question of the form "How many *U* does *A* have more/less than *B*?"

The generator reproduces the study panel's measured properties: anchors and update sizes of 2–20, quantities kept within 2–120 (the study panel reached 123), half of the comparisons with the newly derived person as subject, and distinct names within a document.

**Vocabulary.** The 52 names and 51 units are MathGAP v1 vocabulary ([revision 5724e4f](https://github.com/eth-lre/mathgap-experiments/tree/5724e4f65048a62c87da8705c73117a04a4457c3); see [the license](../MathGAP-LICENSE.txt)), the same lists the study panel and training parents use. A depth-32 document needs 66 distinct names, so D32 adds 20 common first names (`SUPPLEMENTARY_NAMES` in `panels.py`). D16n uses the same extended pool at depth 16, which lets name effects be separated from depth effects. A 64-update panel would need 130 names and was not generated.

**Answer signs.** Every panel balances positive, negative and zero answers, so a model cannot succeed by always reporting an absolute difference. The training parents all have positive answers, so results must also be reported by sign (`correct_<sign>` in the scores).

**Disjointness.** No panel question shares either duplicate key with the 512 training parents, the 1,024 study-panel questions, or any other ladder panel. The two keys are the pair of signed update sequences and the multiset of premise numbers. The list of 1,184 questions screened by the original allocator is not available, so it could not be excluded. An exact repeat is unlikely, because a question would have to reproduce a full random draw of signed updates, but it cannot be ruled out.

**Access rules.** Inference reads only the `*.inputs.json.gz` files. Scoring opens the matching `*.references.json.gz`, which also holds every gold route (`path`), the holders along it, and their values.
