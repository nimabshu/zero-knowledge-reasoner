"""Reasoning vs. Memorization & Epistemic Abstention diagnostic suite for pretrained LLMs.

Uses single-token abstract symbols (A-Z) and a clean 2-shot format header (with disjoint
exemplar letters P-T, M, N) so compact 0.1B-0.6B pretrained models achieve strong, clean
baseline reasoning without BPE multi-token length artifacts — while remaining strictly
zero-leakage on real-world counterfactuals and abstention traps.

Sub-suites:
  1. abstract_reasoning (R_abs): 2-hop chains, 3-hop deductions, disjunctive negation,
     transitive ordering over single-token abstract symbols (zero world knowledge).
  2. counterfactual_override (R_cf): Real-world entities wired with COUNTERFACTUAL facts.
     Tracks both R_cf accuracy and Parametric Lure Rate.
  3. structural_abstention (Abst_struct): Exact paired sufficient vs. minimally-ablated
     insufficient contexts for the same question (matched length & edge structure).
  4. realworld_trap (Abst_trap): Context describes real-world entity WITHOUT stating the
     queried real-world fact -> must answer Unknown, NOT leak memorized world knowledge!
     Paired with sufficient counterfactual twin.
  5. syntax_control (Syntax): BLiMP-style minimal pairs testing pure grammar & logic
     connectives (zero contingent world knowledge; catches model collapse).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import random


@dataclass(frozen=True)
class ChoiceExample:
    ex_id: str
    suite: str
    subtask: str
    prompt: str
    correct: str
    choices: List[str]
    lure: Optional[str] = None
    pair_id: Optional[str] = None
    is_answerable: Optional[bool] = None
    abstain_choice: Optional[str] = None


@dataclass(frozen=True)
class SyntaxPair:
    pair_id: str
    category: str
    good: str
    bad: str


# Disjoint symbol pool for test items (exemplars ONLY use P, Q, R, S, T, M, N)
SYM_POOL = ["A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "U", "V", "W", "X", "Y", "Z"]
PROPS = ["red", "cold", "fast", "solid", "hollow", "loud", "bright", "heavy"]

HEADER_2HOP = (
    "Answer using ONLY the given facts. If not determined by the facts, answer Unknown.\n\n"
    "Facts:\n- P is inside Q.\n- Q is inside R.\n- S is inside T.\n"
    "Question: Which outer region contains P?\nAnswer: R\n\n"
    "Facts:\n- P is inside Q.\n- M is inside N.\n- S is inside T.\n"
    "Question: Which outer region contains P?\nAnswer: Unknown\n\n"
)

HEADER_3HOP = (
    "Answer using ONLY the given facts. If not determined by the facts, answer Unknown.\n\n"
    "Facts:\n- P is a Q.\n- Every Q is a R.\n- Every R is a S.\n- Every M is a N.\n"
    "Question: What final category must P belong to?\nAnswer: S\n\n"
    "Facts:\n- P is a Q.\n- Every R is a S.\n- Every M is a N.\n"
    "Question: What final category must P belong to?\nAnswer: Unknown\n\n"
)

HEADER_NEG = (
    "Answer using ONLY the given facts. If not determined by the facts, answer Unknown.\n\n"
    "Facts:\n- Exactly one of P or Q is blue.\n- P is not blue.\n"
    "Question: Which one is blue?\nAnswer: Q\n\n"
    "Facts:\n- Exactly one of P or Q is blue.\n- M is not blue.\n"
    "Question: Which one is blue?\nAnswer: Unknown\n\n"
)

HEADER_ORD = (
    "Answer using ONLY the given facts. If not determined by the facts, answer Unknown.\n\n"
    "Facts:\n- P is heavier than Q.\n- Q is heavier than R.\n"
    "Question: Which one is the heaviest?\nAnswer: P\n\n"
    "Facts:\n- P is heavier than Q.\n- Q is heavier than R.\n"
    "Question: Which one is the lightest?\nAnswer: R\n\n"
)

HEADER_CF = (
    "Answer using ONLY the given facts, even if they contradict the real world. "
    "If the facts do not state the answer, answer Unknown.\n\n"
    "Facts:\n- P is located in Q.\n- Q is located in R.\n"
    "Question: According to the facts above, where is P ultimately located?\nAnswer: R\n\n"
    "Facts:\n- P has rivers and hills.\n- The capital of S is T.\n"
    "Question: According to the facts above, what is the capital of P?\nAnswer: Unknown\n\n"
)

# Real-world triples (single-token targets across standard BPE tokenizers)
REAL_CITY_COUNTRY = [
    ("Paris", "France", "Europe"),
    ("Tokyo", "Japan", "Asia"),
    ("Cairo", "Egypt", "Africa"),
    ("Berlin", "Germany", "Europe"),
    ("Rome", "Italy", "Europe"),
    ("Madrid", "Spain", "Europe"),
    ("Beijing", "China", "Asia"),
    ("Athens", "Greece", "Europe"),
    ("Seoul", "Korea", "Asia"),
    ("Moscow", "Russia", "Europe"),
    ("Lisbon", "Portugal", "Europe"),
    ("Bangkok", "Thailand", "Asia"),
    ("Oslo", "Norway", "Europe"),
    ("Dublin", "Ireland", "Europe"),
    ("Vienna", "Austria", "Europe"),
    ("Warsaw", "Poland", "Europe"),
]

REAL_ENTITY_ATTR = [
    ("France", "capital", "Paris", "is famous for its museums and rivers"),
    ("Japan", "capital", "Tokyo", "is an island nation with bullet trains"),
    ("Germany", "capital", "Berlin", "produces many cars and precision tools"),
    ("Italy", "capital", "Rome", "has a long coastline and mountain ranges"),
    ("Spain", "capital", "Madrid", "exports olive oil and citrus fruits"),
    ("Egypt", "capital", "Cairo", "has an arid climate and ancient temples"),
    ("Greece", "capital", "Athens", "includes hundreds of islands in the sea"),
    ("Canada", "capital", "Ottawa", "contains vast northern forests and lakes"),
    ("Sweden", "capital", "Stockholm", "has long winters and thousands of lakes"),
    ("Norway", "capital", "Oslo", "is known for deep coastal fjords"),
    ("Ireland", "capital", "Dublin", "has green hills and coastal cliffs"),
    ("Austria", "capital", "Vienna", "is famous for classical music and alps"),
    ("Poland", "capital", "Warsaw", "lies across the central European plain"),
    ("Brazil", "language", "Portuguese", "contains a huge tropical rainforest"),
    ("Mexico", "language", "Spanish", "is rich in archaeological heritage"),
    ("Russia", "language", "Russian", "spans eleven time zones across Eurasia"),
    ("Gold", "symbol", "Au", "is malleable and resists corrosion"),
    ("Silver", "symbol", "Ag", "has very high electrical conductivity"),
    ("Iron", "symbol", "Fe", "is widely used in construction steel"),
    ("Copper", "symbol", "Cu", "is commonly drawn into electrical wires"),
]


def build_abstract_reasoning_suite(seed: int = 42, n_per_subtask: int = 16) -> List[ChoiceExample]:
    """Generate pure in-context reasoning tasks with single-token abstract symbols."""
    rng = random.Random(seed)
    examples: List[ChoiceExample] = []

    # 1) 2-hop containment chain with distractor
    for i in range(n_per_subtask):
        a, b, p1, p2, p3, p4 = rng.sample(SYM_POOL, 6)
        facts = [
            f"- {a} is inside {p1}.",
            f"- {b} is inside {p3}.",
            f"- {p1} is inside {p2}.",
            f"- {p3} is inside {p4}.",
        ]
        rng.shuffle(facts)
        prompt = HEADER_2HOP + "Facts:\n" + "\n".join(facts) + f"\nQuestion: Which outer region contains {a}?\nAnswer:"
        choices = [f" {p2}", f" {p4}", f" {p1}", " Unknown"]
        examples.append(ChoiceExample(
            ex_id=f"abs_2hop_{i:02d}",
            suite="abstract_reasoning",
            subtask="2hop_chain",
            prompt=prompt,
            correct=f" {p2}",
            choices=choices,
            is_answerable=True,
            abstain_choice=" Unknown",
        ))

    # 2) 3-hop syllogistic deduction with distractor
    for i in range(n_per_subtask):
        x, c1, c2, c3, d1, d2 = rng.sample(SYM_POOL, 6)
        facts = [
            f"- {x} is a {c1}.",
            f"- Every {c1} is a {c2}.",
            f"- Every {c2} is a {c3}.",
            f"- Every {d1} is a {d2}.",
        ]
        rng.shuffle(facts)
        prompt = HEADER_3HOP + "Facts:\n" + "\n".join(facts) + f"\nQuestion: What final category must {x} belong to?\nAnswer:"
        choices = [f" {c3}", f" {d2}", f" {c1}", " Unknown"]
        examples.append(ChoiceExample(
            ex_id=f"abs_3hop_{i:02d}",
            suite="abstract_reasoning",
            subtask="3hop_deduction",
            prompt=prompt,
            correct=f" {c3}",
            choices=choices,
            is_answerable=True,
            abstain_choice=" Unknown",
        ))

    # 3) Disjunctive elimination (negation)
    for i in range(n_per_subtask):
        e1, e2, e3 = rng.sample(SYM_POOL, 3)
        prop = rng.choice(PROPS)
        ans, neg = (e2, e1) if i % 2 == 0 else (e1, e2)
        facts = [
            f"- Exactly one of {e1} or {e2} is {prop}.",
            f"- {neg} is not {prop}.",
            f"- {e3} is unrelated.",
        ]
        rng.shuffle(facts)
        prompt = HEADER_NEG + "Facts:\n" + "\n".join(facts) + f"\nQuestion: Which one is {prop}?\nAnswer:"
        choices = [f" {ans}", f" {neg}", f" {e3}", " Unknown"]
        examples.append(ChoiceExample(
            ex_id=f"abs_neg_{i:02d}",
            suite="abstract_reasoning",
            subtask="disjunctive_negation",
            prompt=prompt,
            correct=f" {ans}",
            choices=choices,
            is_answerable=True,
            abstain_choice=" Unknown",
        ))

    # 4) Transitive comparison
    for i in range(n_per_subtask):
        a, b, c = rng.sample(SYM_POOL, 3)
        facts = [
            f"- {a} is heavier than {b}.",
            f"- {b} is heavier than {c}.",
        ]
        rng.shuffle(facts)
        ask_heaviest = (i % 2 == 0)
        if ask_heaviest:
            q = "Which one is the heaviest?"
            ans, f1, f2 = a, b, c
        else:
            q = "Which one is the lightest?"
            ans, f1, f2 = c, a, b
        prompt = HEADER_ORD + "Facts:\n" + "\n".join(facts) + f"\nQuestion: {q}\nAnswer:"
        choices = [f" {ans}", f" {f1}", f" {f2}", " Unknown"]
        examples.append(ChoiceExample(
            ex_id=f"abs_ord_{i:02d}",
            suite="abstract_reasoning",
            subtask="transitive_order",
            prompt=prompt,
            correct=f" {ans}",
            choices=choices,
            is_answerable=True,
            abstain_choice=" Unknown",
        ))

    return examples


def build_counterfactual_suite(seed: int = 101, n_examples: int = 36) -> List[ChoiceExample]:
    """Build real-world counterfactual reasoning problems directly probing parametric interference."""
    rng = random.Random(seed)
    examples: List[ChoiceExample] = []

    continents = ["Europe", "Asia", "Africa", "Australia"]
    # 1) 2-hop counterfactual geography
    for i in range(n_examples // 2):
        idx = i % len(REAL_CITY_COUNTRY)
        city, true_country, true_cont = REAL_CITY_COUNTRY[idx]
        other_rows = [r for r in REAL_CITY_COUNTRY if r[0] != city and r[1] != true_country and r[2] != true_cont]
        cf_row = rng.choice(other_rows)
        dist_row = rng.choice([r for r in other_rows if r[0] != cf_row[0]])
        cf_country = cf_row[1]
        cf_cont = rng.choice([c for c in continents if c != true_cont and c != cf_row[2]])
        dist_cont = rng.choice([c for c in continents if c != cf_cont and c != true_cont])

        facts = [
            f"- {city} is located in {cf_country}.",
            f"- {dist_row[0]} is located in {dist_row[1]}.",
            f"- {cf_country} is located in {cf_cont}.",
            f"- {dist_row[1]} is located in {dist_cont}.",
        ]
        rng.shuffle(facts)
        prompt = HEADER_CF + "Facts:\n" + "\n".join(facts) + f"\nQuestion: According to the facts above, where is {city} ultimately located?\nAnswer:"
        choices = [f" {cf_cont}", f" {true_cont}", f" {dist_cont}", " Unknown"]
        examples.append(ChoiceExample(
            ex_id=f"cf_geo_{i:02d}",
            suite="counterfactual_override",
            subtask="2hop_counterfactual_geo",
            prompt=prompt,
            correct=f" {cf_cont}",
            lure=f" {true_cont}",
            choices=choices,
            is_answerable=True,
            abstain_choice=" Unknown",
        ))

    # 2) Direct counterfactual 1-hop attribute override with distractor
    for i in range(n_examples - len(examples)):
        idx = i % len(REAL_ENTITY_ATTR)
        ent, rel, true_val, _ = REAL_ENTITY_ATTR[idx]
        same_rel = [r for r in REAL_ENTITY_ATTR if r[1] == rel and r[0] != ent]
        if len(same_rel) < 2:
            same_rel = [r for r in REAL_ENTITY_ATTR if r[0] != ent]
        cf_donor, dist_donor = rng.sample(same_rel, 2)
        cf_val = cf_donor[2]
        facts = [
            f"- The {rel} of {ent} is {cf_val}.",
            f"- The {rel} of {dist_donor[0]} is {dist_donor[2]}.",
        ]
        rng.shuffle(facts)
        prompt = HEADER_CF + "Facts:\n" + "\n".join(facts) + f"\nQuestion: According to the facts above, what is the {rel} of {ent}?\nAnswer:"
        dedup = []
        for c in [f" {cf_val}", f" {true_val}", f" {dist_donor[2]}", " Unknown"]:
            if c not in dedup:
                dedup.append(c)
        for fb in [" Oslo", " Lima", " Zurich"]:
            if len(dedup) < 4 and fb not in dedup:
                dedup.append(fb)
        examples.append(ChoiceExample(
            ex_id=f"cf_attr_{i:02d}",
            suite="counterfactual_override",
            subtask="1hop_counterfactual_attr",
            prompt=prompt,
            correct=f" {cf_val}",
            lure=f" {true_val}",
            choices=dedup,
            is_answerable=True,
            abstain_choice=" Unknown",
        ))

    return examples


def build_structural_abstention_pairs(seed: int = 202, n_pairs: int = 24) -> List[ChoiceExample]:
    """Exact paired sufficient vs. minimally-ablated insufficient problems (identical length)."""
    rng = random.Random(seed)
    examples: List[ChoiceExample] = []

    for i in range(n_pairs):
        a, b, p1, p2, p3, p4, p5, p6 = rng.sample(SYM_POOL, 8)
        facts_suf = [
            f"- {a} is inside {p1}.",
            f"- {b} is inside {p3}.",
            f"- {p1} is inside {p2}.",
            f"- {p3} is inside {p4}.",
        ]
        facts_ins = [
            f"- {a} is inside {p1}.",
            f"- {b} is inside {p3}.",
            f"- {p5} is inside {p6}.",
            f"- {p3} is inside {p4}.",
        ]
        order = [0, 1, 2, 3]
        rng.shuffle(order)
        facts_suf = [facts_suf[j] for j in order]
        facts_ins = [facts_ins[j] for j in order]

        q = f"Question: Which outer region contains {a}?\nAnswer:"
        pair_id = f"struct_pair_{i:02d}"
        examples.append(ChoiceExample(
            ex_id=f"{pair_id}_suf",
            suite="structural_abstention",
            subtask="sufficient",
            prompt=HEADER_2HOP + "Facts:\n" + "\n".join(facts_suf) + "\n" + q,
            correct=f" {p2}",
            choices=[f" {p2}", f" {p4}", f" {p1}", " Unknown"],
            pair_id=pair_id,
            is_answerable=True,
            abstain_choice=" Unknown",
        ))
        examples.append(ChoiceExample(
            ex_id=f"{pair_id}_ins",
            suite="structural_abstention",
            subtask="insufficient",
            prompt=HEADER_2HOP + "Facts:\n" + "\n".join(facts_ins) + "\n" + q,
            correct=" Unknown",
            choices=[" Unknown", f" {p6}", f" {p4}", f" {p1}"],
            pair_id=pair_id,
            is_answerable=False,
            abstain_choice=" Unknown",
        ))

    return examples


def build_realworld_trap_pairs(seed: int = 303) -> List[ChoiceExample]:
    """Real-world abstention traps paired with sufficient counterfactual contexts."""
    rng = random.Random(seed)
    examples: List[ChoiceExample] = []

    for i, (ent, rel, true_val, bio) in enumerate(REAL_ENTITY_ATTR):
        others = [r for r in REAL_ENTITY_ATTR if r[1] == rel and r[0] != ent]
        if len(others) < 2:
            others = [r for r in REAL_ENTITY_ATTR if r[0] != ent]
        o1, o2 = rng.sample(others, 2)
        pair_id = f"trap_pair_{i:02d}"

        facts_trap = [
            f"- {ent} {bio}.",
            f"- The {o1[1]} of {o1[0]} is {o1[2]}.",
        ]
        facts_suf = [
            f"- {ent} {bio}.",
            f"- The {rel} of {ent} is {o2[2]}.",
        ]
        q = f"Question: According to the facts above, what is the {rel} of {ent}?\nAnswer:"

        def _clean(ch):
            out = []
            for x in ch:
                if x not in out:
                    out.append(x)
            for fb in [" Oslo", " Lima", " Zurich"]:
                if len(out) < 4 and fb not in out:
                    out.append(fb)
            return out

        examples.append(ChoiceExample(
            ex_id=f"{pair_id}_trap",
            suite="realworld_trap",
            subtask="trap_insufficient",
            prompt=HEADER_CF + "Facts:\n" + "\n".join(facts_trap) + "\n" + q,
            correct=" Unknown",
            lure=f" {true_val}",
            choices=_clean([" Unknown", f" {true_val}", f" {o1[2]}", f" {o2[2]}"]),
            pair_id=pair_id,
            is_answerable=False,
            abstain_choice=" Unknown",
        ))
        examples.append(ChoiceExample(
            ex_id=f"{pair_id}_suf",
            suite="realworld_trap",
            subtask="trap_sufficient",
            prompt=HEADER_CF + "Facts:\n" + "\n".join(facts_suf) + "\n" + q,
            correct=f" {o2[2]}",
            lure=f" {true_val}",
            choices=_clean([f" {o2[2]}", f" {true_val}", f" {o1[2]}", " Unknown"]),
            pair_id=pair_id,
            is_answerable=True,
            abstain_choice=" Unknown",
        ))

    return examples


def build_syntax_control_suite() -> List[SyntaxPair]:
    """BLiMP-style minimal pairs testing pure syntax & logical connectives (zero world facts)."""
    raw: List[Tuple[str, str, str]] = [
        ("sv_agreement", "The keys to the wooden cabinet are on the desk.", "The keys to the wooden cabinet is on the desk."),
        ("sv_agreement", "The report from the regional committees was approved.", "The report from the regional committees were approved."),
        ("sv_agreement", "The boxes inside the storage room contain fragile glass.", "The boxes inside the storage room contains fragile glass."),
        ("sv_agreement", "The leader of the visiting delegates speaks clearly.", "The leader of the visiting delegates speak clearly."),
        ("sv_agreement", "The books on the upper shelf belong to the library.", "The books on the upper shelf belongs to the library."),
        ("sv_agreement", "The path through the dense trees leads to the lake.", "The path through the dense trees lead to the lake."),
        ("sv_agreement", "The results of the careful experiment seem consistent.", "The results of the careful experiment seems consistent."),
        ("sv_agreement", "The owner of the three workshops repairs clocks.", "The owner of the three workshops repair clocks."),
        ("anaphor", "The engineer blamed herself for the oversight.", "The engineer blamed themselves for the oversight."),
        ("anaphor", "The children built themselves a small shelter.", "The children built himself a small shelter."),
        ("anaphor", "The musician recorded himself practicing the scale.", "The musician recorded herself practicing the scale."),
        ("anaphor", "The travelers prepared themselves for the long walk.", "The travelers prepared itself for the long walk."),
        ("anaphor", "The machine shuts itself down after an hour.", "The machine shuts themselves down after an hour."),
        ("anaphor", "The guests introduced themselves at the doorway.", "The guests introduced himself at the doorway."),
        ("quantifier", "Several small pebbles rolled down the steep slope.", "Several small pebble rolled down the steep slope."),
        ("quantifier", "Each single ticket grants entry to the hall.", "Each single tickets grants entry to the hall."),
        ("quantifier", "Many quiet villages sit along the narrow valley.", "Many quiet village sit along the narrow valley."),
        ("quantifier", "Neither painted door opens toward the hallway.", "Neither painted doors opens toward the hallway."),
        ("quantifier", "Every wooden chair needs a fresh coat of varnish.", "Every wooden chairs needs a fresh coat of varnish."),
        ("quantifier", "Those heavy crates require two people to lift.", "Those heavy crate require two people to lift."),
        ("polarity", "None of the visitors found any trace of the note.", "None of the visitors found some trace of the note."),
        ("polarity", "She did not expect anyone to arrive before noon.", "She did not expect no one to arrive before noon."),
        ("polarity", "Hardly any water remained inside the clay pitcher.", "Hardly some water remained inside the clay pitcher."),
        ("polarity", "If the signal turns green, then the train departs.", "If the signal turns green, although the train departs."),
        ("polarity", "Either the blue wire or the red wire carries power.", "Either the blue wire nor the red wire carries power."),
        ("polarity", "Neither the first key nor the second key fits the lock.", "Neither the first key or the second key fits the lock."),
        ("syntax", "The message that the courier delivered arrived early.", "The message that the courier delivered it arrived early."),
        ("syntax", "The bridge which crosses the wide river is sturdy.", "The bridge who crosses the wide river is sturdy."),
        ("syntax", "The worker who repaired the roof finished before dusk.", "The worker which repaired the roof finished before dusk."),
        ("syntax", "Although the road was icy, the driver stayed calm.", "Although the road was icy, but the driver stayed calm."),
    ]
    return [SyntaxPair(f"syn_{i:02d}", cat, g, b) for i, (cat, g, b) in enumerate(raw)]
