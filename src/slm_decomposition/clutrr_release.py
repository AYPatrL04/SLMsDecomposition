"""Plan Section 17: CLUTRR's own released test sets (v1), converted to our story format for V3.

Source: the CLUTRR v1 release (Sinha et al. 2019; CC-BY-NC 4.0) as read by the Hugging Face loader
`CLUTRR/v1` (revision a8158d1f) from `kliang5/CLUTRR_huggingface_dataset` at commit e5b49694; one
`test.csv` per set under $SLM_EXTERNAL/clutrr-v1/<set>/. Only test splits are used; nothing is trained.

Conversion (fixed before any model saw the stories):
- names lose their square brackets; where a bracketed name is followed only by whitespace and another
  bracketed name, a full stop is inserted (the release drops it between two template chunks); a final
  full stop is added if missing; each repair is counted;
- the question is ours, "How is B related to A? (B is A's what?)", for the release's query (A, B), whose
  label means "B is A's label"; `niece` becomes our spelling `neice`;
- people and genders come from the release's `genders` field; gold edges are its typed `story_edges`
  ("B is A's type" for edge (A, B)); the robustness sets' noise edges have no type and are left out;
- the whole story is one chunk, so `xtasks.clutrr_gold` assigns each edge to the first sentence by which
  both people are named (approximate step gold; not reported for the robustness sets).

Each reference also records, from gold data only:
- `proof_sound`: the release's proof uses neither of CLUTRR's two unsound rules (clutrr.UNSOUND);
- `gold_solves`: whether `clutrr_solve_any_order` on perfect translations of the typed edges gives the
  label, with the sound rules and with CLUTRR's full rule store (xtasks.RELEASE_RULES);
- `text_check`: the story segmented back into CLUTRR's crowd templates: `contradiction` if a template has
  a possessive phrase that contradicts the relation it was filed under (the text states a relation
  backwards, so a faithful translation cannot give the label), `llm_rejected` if a template only failed
  one of CLUTRR's own LLM checks, `kept` if every template passes our generator's filter
  (clutrr.load_pools), `unsegmented` if no segmentation was found. Needs the CLUTRR source checkout.

    python -I -m slm_decomposition.clutrr_release      # writes data/clutrr/release.* and the manifest
"""
import argparse
import ast
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys

from . import clutrr, xtasks
from .common import sha256, write_json
from .panels import write_gz

RELEASE = clutrr.EXTERNAL / "clutrr-v1"
SOURCE = {"loader": "CLUTRR/v1", "loader_revision": "a8158d1f",
          "repository": "kliang5/CLUTRR_huggingface_dataset", "commit": "e5b496941e91abb7c319d2618a3ce96752bc4ab7",
          "license": "CC-BY-NC 4.0"}
SETS = {"gen23": "gen_train23_test2to10", "gen234": "gen_train234_test2to10",
        "rob-clean": "rob_train_clean_23_test_all_23", "rob-sup": "rob_train_sup_23_test_all_23",
        "rob-irr": "rob_train_irr_23_test_all_23", "rob-disc": "rob_train_disc_23_test_all_23"}
NOISE = {"1": "none", "2": "supporting", "3": "irrelevant", "4": "disconnected"}  # task_<noise>.<k>
FIX = {"niece": "neice"}
ENTITY = re.compile(r"ENT_(\d+)_(male|female)")
WORST = ("kept", "llm_rejected", "contradiction")


def repair(story):
    """The release's story text as our document, and the count of each repair."""
    counts = Counter()
    text, n = re.subn(r"\]\s+\[", "]. [", story.strip())
    counts["full stop inserted between chunks"] += n
    text = re.sub(r"\[([^\[\]]*)\]", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text.endswith((".", "!", "?")):
        text += "."
        counts["final full stop added"] += 1
    return text, counts


class Templates:
    """CLUTRR's crowd templates (train and test pools) as patterns over the release's bracketed stories."""

    def __init__(self, source=clutrr.SOURCE):
        rules = clutrr.load_rules(source)
        pools, _ = clutrr.load_pools(rules, source)
        kept = {t for pool in pools.values() for by in pool.values() for ts in by.values() for t in ts}
        filed = {}
        for split in ("train", "test"):
            raw = json.loads((source / "templates" / "amt" / f"{split}.json").read_text())
            for key, by_gender in raw.items():
                for genders, templates in by_gender.items():
                    for t in templates:
                        filed.setdefault(t, []).append((key, genders))
        self.patterns = {}  # first word (or "[" for a name) -> [(pattern, verdict)]
        for t, where in filed.items():
            if t in kept:
                verdict = "kept"
            elif any(not clutrr.consistent(t, [clutrr.WORD[w][0] for w in re.findall(r"[a-z]+-in-law|[a-z]+", key)],
                                           genders.split("-"), rules) for key, genders in where):
                verdict = "contradiction"
            else:
                verdict = "llm_rejected"
            self.patterns.setdefault(self._head(t), []).append((self._pattern(t), verdict))

    @staticmethod
    def _head(text):
        """Index key: "[" for a name, else the first three letters of the first word ("" if none)."""
        if text.startswith(("ENT_", "[")):
            return "["
        m = re.match(r"[A-Za-z]+", text)
        return m.group(0)[:3].lower() if m else ""

    @staticmethod
    def _pattern(template):
        out, seen, pos = [], set(), 0
        for m in ENTITY.finditer(template):
            out.append(re.escape(template[pos:m.start()]))
            i = m.group(1)
            out.append(rf"\[(?P=e{i})\]" if i in seen else rf"\[(?P<e{i}>[A-Za-z]+)\]")
            seen.add(i)
            pos = m.end()
        out.append(re.escape(template[pos:].rstrip().rstrip(".")) + r"\.?")
        return re.compile("".join(out).replace(r"\ ", r"\s+"))

    def segment(self, story):
        """Verdicts of the templates that make up the story, longest match first, or None."""
        def go(pos):
            while pos < len(story) and story[pos].isspace():
                pos += 1
            if pos == len(story):
                return []
            candidates = self.patterns.get(self._head(story[pos:pos + 40]), []) + self.patterns.get("", [])
            options = sorted(((m.end(), v) for rx, v in candidates for m in [rx.match(story, pos)] if m), reverse=True)
            for end, verdict in options:
                rest = go(end)
                if rest is not None:
                    return [verdict] + rest
            return None
        return go(0)

    def check(self, story):
        verdicts = self.segment(story)
        if verdicts is None:
            return "unsegmented"
        return max(verdicts, key=WORST.index)


def convert(row, set_name, templates=None):
    """One release row -> (our input row, our reference, repair counts)."""
    people = [p.split(":")[0] for p in row["genders"].split(",")]
    gender = dict(p.split(":") for p in row["genders"].split(","))
    edges, types = ast.literal_eval(row["story_edges"]), ast.literal_eval(row["edge_types"])
    typed = [[people[a], FIX.get(t, t), people[b]] for (a, b), t in zip(edges, types)]
    answer = FIX.get(row["target_text"], row["target_text"])
    if answer not in clutrr.WORD or any(w not in clutrr.WORD for _, w, _ in typed):
        raise ValueError(f"relation outside our vocabulary in {row['id']}")
    qa, qb = ast.literal_eval(row["query"])
    noise, k = re.fullmatch(r"task_(\d+)\.(\d+)", row["task_name"]).groups()
    document, repairs = repair(row["story"])
    question = clutrr.question({"query": [qa, qb]})
    world = [line for a, w, b in typed for line in xtasks.both_directions(a, w, b, gender[a])]
    solves = {name: xtasks.clutrr_solve_any_order(world, question, rules)[0] == answer
              for name, rules in (("sound", xtasks.RULES), ("release", xtasks.RELEASE_RULES))}
    rel = lambda w: clutrr.WORD[FIX.get(w, w)][0]  # noqa: E731
    proof = [(rel(a[1]), rel(b[1])) for d in ast.literal_eval(row["proof_state"]) for _, (a, b) in d.items()]
    ident = f"{set_name}-{row['id']}"
    reference = {"people": people, "genders": [gender[p] for p in people],
                 "chunks": [{"text": document, "edges": typed}], "query": [qa, qb], "answer": answer, "k": int(k),
                 "set": set_name, "noise": NOISE[noise], "release_id": row["id"], "f_comb": row["f_comb"],
                 "untyped_edges": len(edges) - len(types), "proof_sound": not any(p in clutrr.UNSOUND for p in proof),
                 "gold_solves": solves, "text_check": templates.check(row["story"]) if templates else None}
    return {"id": ident, "k": int(k), "document": document, "question": question}, reference, repairs


def build(release=RELEASE, out=clutrr.OUT):
    csv.field_size_limit(10 ** 9)
    templates = Templates()
    inputs, references, repairs, summary, hashes = [], {}, Counter(), {}, {}
    for set_name, folder in SETS.items():
        path = Path(release) / folder / "test.csv"
        hashes[folder] = sha256(path)
        counts = Counter()
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                inp, ref, rep = convert(row, set_name, templates)
                if inp["id"] in references:
                    raise ValueError(f"duplicate id {inp['id']}")
                inputs.append(inp)
                references[inp["id"]] = ref
                repairs.update(rep)
                counts["stories"] += 1
                counts[f"text_check={ref['text_check']}"] += 1
                counts["proof_sound"] += ref["proof_sound"]
                counts["gold_solves_sound"] += ref["gold_solves"]["sound"]
                counts["gold_solves_release"] += ref["gold_solves"]["release"]
                counts["sentences"] += len(xtasks.segment(inp["document"]))
        summary[set_name] = dict(counts)
    write_gz(out / "release.inputs.json.gz", inputs)
    write_gz(out / "release.references.json.gz", references)
    write_json(out / "release-manifest.json", {
        "purpose": "Plan Section 17: V3 on CLUTRR's own released test sets (converted; nothing trained on them)",
        "source": SOURCE, "sets": SETS, "downloaded_file_sha256": hashes, "clutrr_templates_commit": clutrr.SOURCE_COMMIT,
        "repairs": dict(repairs), "summary": summary,
        "files": {n: sha256(out / n) for n in ("release.inputs.json.gz", "release.references.json.gz")}})
    print(json.dumps({"repairs": dict(repairs), "summary": summary}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release", type=Path, default=RELEASE)
    args = parser.parse_args()
    sys.setrecursionlimit(10000)
    build(args.release)


if __name__ == "__main__":
    main()
