"""Literal MathGAP action fields and their deterministic signed conversion."""
from dataclasses import asdict, dataclass
import json

from .fuzzy import HELD_OUT, canonical_statement
from .source_check import parse_fact


RELATIONS = {
    "more_than": ("more", 1), "fewer_than": ("fewer", -1), "less_than": ("less", -1),
    "more_does": ("more", 1), "fewer_does": ("fewer", -1), "owns_more": ("more", 1),
    "short_of": ("short of", -1), "behind": ("behind", -1), "ahead_of": ("ahead of", 1),
    "outnumber": ("outnumber", 1), "exceeds": ("exceeds", 1),
    "outnumbered_by": ("outnumbered by", -1), "exceeded_by": ("exceeded by", -1), "extra": ("extra", 1),
    "to_match": ("to match", -1), "lacks": ("lacks", -1), "surplus": ("surplus", 1),
}
SIGNS = dict(RELATIONS.values())
PREFIX = "Action: "
INSTRUCTION = (
    "Extract facts only from the line after 'Sentence:'. Use the earlier sentences to resolve references. "
    "Write one line per fact as Action: followed by a JSON object with keys subject, other, phrase, amount, unit. "
    "Copy the relation cue in the sentence into phrase. Write amount as a nonnegative integer. For a stated "
    "count set other and phrase to null. Use None for a sentence with no quantity facts."
)


@dataclass(frozen=True)
class Action:
    subject: str
    other: str | None
    phrase: str | None
    amount: int
    unit: str

    def canonical(self):
        sign = 1 if self.other is None else SIGNS[self.phrase]
        return canonical_statement(self.subject.title(), sign * self.amount, self.unit, self.other and self.other.title())

    def target(self):
        return PREFIX + json.dumps(asdict(self), ensure_ascii=False, separators=(",", ":"))


def prompt(original):
    return original.split("\n\n", 1)[0] + "\n\n" + INSTRUCTION


def parse(text, allow_unmapped=False):
    if not text.startswith(PREFIX):
        return None
    try:
        fields = json.loads(text[len(PREFIX):])
        action = Action(**fields)
    except (ValueError, TypeError):
        return None
    if (not isinstance(action.subject, str) or not isinstance(action.unit, str)
            or type(action.amount) is not int or action.amount < 0):
        return None
    if action.other is None:
        if action.phrase is not None:
            return None
    elif not isinstance(action.other, str) or not isinstance(action.phrase, str):
        return None
    elif action.phrase.casefold() not in SIGNS and not allow_unmapped:
        return None
    action = Action(action.subject.casefold(), action.other and action.other.casefold(),
                    action.phrase and action.phrase.casefold(), action.amount, action.unit.casefold())
    if action.other is None or action.phrase in SIGNS:
        if parse_fact(action.canonical()) is None:
            return None
    return action


def gold_actions(sentence, *, training=False):
    construction = sentence["construction"]
    kinds = sentence["parts"] if construction == "two_facts" else [construction] * len(sentence["gold"])
    actions = []
    for text, kind in zip(sentence["gold"], kinds, strict=True):
        if training and kind in HELD_OUT:
            raise ValueError(f"Held-out construction in training: {kind}")
        fact = parse_fact(text)
        phrase = RELATIONS[kind][0] if fact.other else None
        row = Action(fact.subject, fact.other, phrase, abs(fact.amount), fact.unit)
        if parse_fact(row.canonical()) != fact or (phrase and phrase not in sentence["text"].casefold()):
            raise ValueError(f"Gold action does not match canonical fact and source cue: {sentence['text']}")
        actions.append(row)
    return actions
