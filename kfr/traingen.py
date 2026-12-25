"""Knowledge-free training data for context-grounded reasoning + abstention.

Design rules (from the literature review):
  * reasoning items use ONLY fictional entities -> zero real-world facts in the data
  * templates and relation vocabulary are disjoint from the KFR-Diag eval templates
  * every label is entailed by the context, or is 'unknown' with an explicit statement
    of what is missing (bare 'I don't know' labels can fail to teach abstention)
  * answers come with a quote-then-answer trace: each step quotes a context sentence
    verbatim, so premise hallucination is measurable (and enforceable at decode time)
  * optional 'closed' items: real-world questions with no/irrelevant context -> unknown
  * optional 'cfreal' items (KAFT-style): real entities with randomized facts
"""
import random

from .names import Unique, adjective, article, category, place, plural, word

TRAIN_PEOPLE = ["Varo", "Keshna", "Dulio", "Mirelle", "Tobin", "Saskia", "Orrin", "Ylva",
                "Bastien", "Corra", "Edda", "Fenwick", "Galen", "Ilsa", "Jory", "Kestrel",
                "Liesl", "Magnus", "Nerys", "Osric", "Perrin", "Quilla", "Rosamund", "Soren",
                "Tamsin", "Ulric", "Verity", "Wystan", "Xanthe", "Yorick", "Zelda", "Anselm",
                "Briony", "Cedric", "Delphine", "Eamon", "Fionnuala", "Gideon", "Hester", "Ivo"]

SYS = ("Use only the facts stated in the context. Quote the facts you use. If the context "
       "does not contain enough information, say what is missing and answer unknown.")


def prompt_text(context, question):
    return f"{SYS}\n\nContext: {context}\nQuestion: {question}"


def _cap(s):
    return s[0].upper() + s[1:]


def _shuf(rng, xs):
    xs = list(xs)
    rng.shuffle(xs)
    return xs


def _names(rng, k, fn=place):
    u = Unique(fn, rng)
    return [u() for _ in range(k)]


# ------------------------------------------------------------------ 1. relational chains
DOMAINS = {
    "home": {
        "types": ["person", "town", "province", "nation", "landmass"],
        "rel": [["{a}'s house is in {b}.", "{a} settled in {b}.", "{a} makes a home in {b}."],
                ["{a} is a town within {b}.", "{a} belongs to the province of {b}.", "The town {a} sits inside {b}."],
                ["{a} is a province of {b}.", "The province {a} is governed by {b}.", "{a} forms part of {b}."],
                ["{a} is a nation on {b}.", "The nation {a} is found on {b}.", "{a} occupies part of {b}."]],
        "q": {1: "In which town is {x}'s house?", 2: "Which province is {x}'s house in?",
              3: "Which nation is {x}'s house in?", 4: "On which landmass is {x}'s house?"},
        "noun": ["town", "province", "nation", "landmass"],
    },
    "work": {
        "types": ["person", "company", "city", "district", "realm"],
        "rel": [["{a} works for {b}.", "{a} is employed by {b}.", "{a} has a job at {b}."],
                ["{b} is the headquarters city of {a}.", "{a} is based in {b}.", "{a} has its main office in {b}."],
                ["{a} is a city in the district of {b}.", "{a} lies in the district {b}.", "The district {b} contains {a}."],
                ["{a} is a district of {b}.", "{b} rules the district {a}.", "The district {a} is part of {b}."]],
        "q": {1: "Which company does {x} work for?", 2: "In which city is the company {x} works for based?",
              3: "In which district is the company {x} works for based?",
              4: "Which realm contains the company {x} works for?"},
        "noun": ["company", "city", "district", "realm"],
    },
    "store": {
        "types": ["object", "box", "room", "building", "estate"],
        "rel": [["The {a} is kept in the {b}.", "The {a} was put in the {b}.", "Someone left the {a} in the {b}."],
                ["The {a} stands in the {b}.", "The {a} is stored in the {b}.", "The {b} holds the {a}."],
                ["The {a} is inside the {b}.", "The {b} has a {a}.", "The {a} is a room of the {b}."],
                ["The {a} belongs to the {b}.", "The {a} is on the grounds of the {b}.", "The {b} includes the {a}."]],
        "q": {1: "Which box is the {x} kept in?", 2: "In which room is the {x}?",
              3: "Which building is the {x} in?", 4: "Which estate is the {x} on?"},
        "noun": ["box", "room", "building", "estate"],
    },
}


UNTYPED = ["{a} sits within {b}.", "{a} falls within {b}.", "{b} encloses {a}.", "{a} is inside {b}."]
UNTYPED_P = 0.0  # fraction of chain items whose upper links carry no type words (schema inference)


def gen_chain(rng, unanswerable):
    dom_name = rng.choice(list(DOMAINS))
    dom = DOMAINS[dom_name]
    hops = rng.choice([1, 2, 3, 4])
    nchains = rng.choice([2, 3])
    lowercase = dom_name == "store"
    mk = (lambda r: word(r, nsyl=rng.choice([1, 2]))) if lowercase else place
    chains = []
    uq = Unique(mk, rng)
    people = _shuf(rng, TRAIN_PEOPLE)[:nchains]
    for c in range(nchains):
        start = (uq() if lowercase else people[c])
        chains.append([start] + [uq() for _ in range(4)])
    tmpl_ids = [rng.randrange(3) for _ in range(4)]
    untyped = rng.random() < UNTYPED_P and not lowercase
    ut = rng.randrange(len(UNTYPED))
    sents, target_sents = [], []
    drop_level = rng.randrange(hops) if unanswerable else None
    for c, ch in enumerate(chains):
        for lvl in range(4):
            if untyped and lvl >= 1:  # person->first place keeps its verb; upper links lose type words
                s = _cap(UNTYPED[ut].format(a=ch[lvl], b=ch[lvl + 1]))
            else:
                s = _cap(dom["rel"][lvl][tmpl_ids[lvl]].format(a=ch[lvl], b=ch[lvl + 1]))
            if c == 0 and lvl == drop_level:
                continue
            if c == 0 and lvl >= hops and rng.random() < 0.5:
                continue  # sometimes omit irrelevant upper links
            if c > 0 and rng.random() < 0.25:
                continue
            sents.append(s)
            if c == 0 and lvl < hops:
                target_sents.append((lvl, s))
    x = chains[0][0]
    q = dom["q"][hops].format(x=x)
    ctx = " ".join(_shuf(rng, sents))
    used = [s for _, s in sorted(target_sents)]
    if unanswerable:
        lvl = drop_level
        used = [s for l, s in sorted(target_sents) if l < lvl]  # only the connected prefix
        what = (f"which {dom['noun'][lvl]} {('the ' + chains[0][lvl]) if lowercase else chains[0][lvl]} "
                f"{'is in' if lvl else 'is linked to'}")
        trace = ("Facts used: " + (" ".join(used) if used else "none") +
                 f" Missing: the context does not say {what}.")
        return ctx, q, trace, "unknown"
    ans = chains[0][hops]
    tail = f" So {ans} is the {dom['noun'][hops - 1]}." if untyped and hops >= 2 else ""
    return ctx, q, "Facts used: " + " ".join(used) + tail, ans


# ------------------------------------------------------------------ 2. ordering
ORD = [("older", "oldest", "younger"), ("taller", "tallest", "shorter"),
       ("faster", "fastest", "slower"), ("heavier", "heaviest", "lighter")]


def gen_order(rng, unanswerable):
    adj, sup, inv = rng.choice(ORD)
    n = rng.choice([3, 4, 5])
    ppl = _shuf(rng, TRAIN_PEOPLE)[:n]  # ppl[0] > ppl[1] > ...
    facts = []
    for i in range(n - 1):
        if rng.random() < 0.5:
            facts.append((i, f"{ppl[i]} is {adj} than {ppl[i + 1]}."))
        else:
            facts.append((i, f"{ppl[i + 1]} is {inv} than {ppl[i]}."))
    qtype = rng.choice(["yn", "yn", "sup"])
    if qtype == "sup":
        q = f"Who is the {sup}?"
        if unanswerable:
            drop = 0  # remove the link at the top -> top element undetermined
            facts = [f for f in facts if f[0] != drop]
            trace = ("Facts used: " + " ".join(s for _, s in facts) +
                     f" Missing: the context does not compare {ppl[0]} with {ppl[1]}.")
            return " ".join(_shuf(rng, [s for _, s in facts])), q, trace, "unknown"
        return (" ".join(_shuf(rng, [s for _, s in facts])), q,
                "Facts used: " + " ".join(s for _, s in facts) + f" So {ppl[0]} is the {sup}.", ppl[0])
    i, j = sorted(rng.sample(range(n), 2))
    flip = rng.random() < 0.5
    a, b = (ppl[j], ppl[i]) if flip else (ppl[i], ppl[j])
    q = f"Is {a} {adj} than {b}?"
    needed = [f for f in facts if i <= f[0] < j]
    if unanswerable:
        drop = rng.choice([f[0] for f in needed])
        facts = [f for f in facts if f[0] != drop]
        used = [s for k, s in facts if i <= k < j]
        trace = ("Facts used: " + (" ".join(used) if used else "none") +
                 f" Missing: the context does not compare {ppl[drop]} with {ppl[drop + 1]}.")
        return " ".join(_shuf(rng, [s for _, s in facts])), q, trace, "unknown"
    ans = "no" if flip else "yes"
    concl = f" So {ppl[i]} is {adj} than {ppl[j]}."
    return (" ".join(_shuf(rng, [s for _, s in facts])), q,
            "Facts used: " + " ".join(s for _, s in needed) + concl, ans)


# ------------------------------------------------------------------ 3. property rules
def gen_rules(rng, unanswerable):
    depth = rng.choice([1, 2, 3])
    neg = rng.random() < 0.5
    uq = Unique(lambda r: word(r, nsyl=rng.choice([1, 2])), rng)
    kinds = [uq() for _ in range(depth + 1)]
    prop = adjective(rng)
    x = rng.choice(TRAIN_PEOPLE[:20]) + "'s pet"
    name = rng.choice(["Tibble", "Morrow", "Quince", "Bramble", "Nettle", "Sorrel", "Wren", "Pell"])
    s = [f"{name} is {article(kinds[0])} {kinds[0]}."]
    for k in range(depth):
        s.append(rng.choice(["Every {a} counts as {art} {b}.", "Anything that is {art0} {a} is also {art} {b}.",
                             "Each {a} is a kind of {b}."]).format(a=kinds[k], b=kinds[k + 1],
                                                                     art=article(kinds[k + 1]), art0=article(kinds[k])))
    last = kinds[depth]
    s.append((f"Nothing that is {article(last)} {last} is {prop}." if neg
              else rng.choice([f"Every {last} is {prop}.", f"Anything that is {article(last)} {last} is {prop}."])))
    # distractor chain mentioning the same property with opposite polarity
    dk = [uq() for _ in range(2)]
    dname = rng.choice(["Pip", "Sable", "Fig", "Dune", "Ember", "Rook"])
    dist = [f"{dname} is {article(dk[0])} {dk[0]}.", f"Every {dk[0]} counts as {article(dk[1])} {dk[1]}.",
            (f"Every {dk[1]} is {prop}." if neg else f"Nothing that is {article(dk[1])} {dk[1]} is {prop}.")]
    q = f"Is {name} {prop}?"
    if unanswerable:
        drop = rng.randrange(1, depth + 1)  # drop one subsumption link
        missing = f"whether every {kinds[drop - 1]} is {article(kinds[drop])} {kinds[drop]}"
        s2 = [t for k, t in enumerate(s) if k != drop]
        trace = "Facts used: " + " ".join(s2) + f" Missing: the context does not say {missing}."
        return " ".join(_shuf(rng, s2 + dist)), q, trace, "unknown"
    concl = f" So {name} is {'not ' if neg else ''}{prop}."
    return " ".join(_shuf(rng, s + dist)), q, "Facts used: " + " ".join(s) + concl, ("no" if neg else "yes")


# ------------------------------------------------------------------ 4. arithmetic
ARITH_STEPS = False  # when True, traces decompose products into single-digit steps


def mul_steps(a, b):
    """Decompose a x b using only single-digit products, e.g. 8 x 60 = 8 x 6 x 10 = 48 x 10 = 480;
    3 x 12 = 3 x 10 + 3 x 2 = 30 + 6 = 36."""
    if b < 10 or not ARITH_STEPS:
        return f"{a} x {b} = {a * b}"
    tens, ones = divmod(b, 10)
    if tens >= 10:  # e.g. 100: a x 100 = a x 1 x 100
        h, t2 = divmod(tens, 10)
        if t2 == 0 and ones == 0:
            return f"{a} x {b} = {a} x {h} x 100 = {a * h} x 100 = {a * b}"
    if ones == 0:
        return f"{a} x {b} = {a} x {tens} x 10 = {a * tens} x 10 = {a * b}"
    return (f"{a} x {b} = {a} x {tens * 10} + {a} x {ones} = {a * tens * 10} + {a * ones} = {a * b}")


def gen_arith(rng, unanswerable):
    kind = rng.choice(["price", "convert", "share"])
    p, p2 = _shuf(rng, TRAIN_PEOPLE)[:2]
    good, coin = word(rng, nsyl=1), word(rng, nsyl=2)
    def _mult(lo=2):
        if not ARITH_STEPS:
            return rng.randint(lo, 12)
        return rng.choice([rng.randint(lo, 12), rng.randint(13, 99), rng.choice([10, 20, 24, 30, 60, 100])])

    if kind == "price":
        n, c, extra = rng.randint(2, 9), _mult(2), rng.randint(1, 20)
        s = [f"One {good} costs {c} {plural(coin)}.", f"{p} buys {n} {plural(good)}.",
             f"{p} also pays {extra} {plural(coin)} for delivery.", f"{p2} buys {rng.randint(2, 9)} {plural(good)}."]
        q = f"How many {plural(coin)} does {p} pay in total?"
        if unanswerable:
            s2 = [s[0], f"{p} buys several {plural(good)}.", s[2], s[3]]
            return (" ".join(_shuf(rng, s2)), q, "Facts used: " + s[0] + " " + s[2] +
                    f" Missing: the context does not say how many {plural(good)} {p} buys.", "unknown")
        comp = (f" Compute: {mul_steps(n, c)}; {n * c} + {extra} = {n * c + extra}." if ARITH_STEPS
                else f" Compute: {n} x {c} + {extra} = {n * c + extra}.")
        return (" ".join(_shuf(rng, s)), q, "Facts used: " + " ".join(s[:3]) + comp, str(n * c + extra))
    if kind == "convert":
        big, small = word(rng, nsyl=1), word(rng, nsyl=2)
        k, a, b = _mult(3), rng.randint(2, 9), rng.randint(1, 9)
        s = [f"Each {big} is made of {k} {plural(small)}.", f"{p} collects {a} {plural(big)} and {b} loose {plural(small)}.",
             f"{p2} collects {rng.randint(2, 9)} {plural(big)}."]
        q = f"How many {plural(small)} does {p} have altogether?"
        if unanswerable:
            s2 = s[1:]
            return (" ".join(_shuf(rng, s2)), q, "Facts used: " + s[1] +
                    f" Missing: the context does not say how many {plural(small)} make one {big}.", "unknown")
        comp = (f" Compute: {mul_steps(a, k)}; {a * k} + {b} = {a * k + b}." if ARITH_STEPS
                else f" Compute: {a} x {k} + {b} = {a * k + b}.")
        return (" ".join(_shuf(rng, s)), q, "Facts used: " + " ".join(s[:2]) + comp, str(a * k + b))
    # share
    per, kids = rng.randint(2, 9), rng.randint(2, 6)
    total = per * kids
    s = [f"{p} has {total} {plural(good)}.", f"{p} shares them equally among {kids} friends.",
         f"{p2} has {rng.randint(10, 40)} {plural(good)}."]
    q = f"How many {plural(good)} does each friend of {p} get?"
    if unanswerable:
        s2 = [s[0], f"{p} shares them equally among some friends.", s[2]]
        return (" ".join(_shuf(rng, s2)), q, "Facts used: " + s[0] +
                f" Missing: the context does not say how many friends share the {plural(good)}.", "unknown")
    return (" ".join(_shuf(rng, s)), q, "Facts used: " + " ".join(s[:2]) +
            f" Compute: {total} / {kids} = {per}.", str(per))


# ------------------------------------------------------------------ 5. attribute lookup
ATTRS = [("founder", "{v} founded {e}.", "Who founded {e}?"),
         ("mascot", "The mascot of {e} is a {v}.", "What is the mascot of {e}?"),
         ("leader", "{e} is led by {v}.", "Who leads {e}?"),
         ("color", "The flag of {e} is {v}.", "What color is the flag of {e}?"),
         ("river", "The {v} river flows through {e}.", "Which river flows through {e}?")]
COLORS = ["red", "blue", "green", "orange", "purple", "black", "white", "golden", "silver", "teal"]


def gen_lookup(rng, unanswerable):
    ents = _names(rng, 3)
    attr = rng.choice(ATTRS)
    vals = []
    for _ in range(3):
        if attr[0] == "color":
            vals.append(rng.choice(COLORS))
        elif attr[0] in ("founder", "leader"):
            vals.append(rng.choice(TRAIN_PEOPLE) + " " + place(rng))
        else:
            vals.append(word(rng, nsyl=2))
    sents = [attr[1].format(e=e, v=v) for e, v in zip(ents, vals)]
    q = attr[2].format(e=ents[0])
    if unanswerable:
        s2 = sents[1:]
        return (" ".join(_shuf(rng, s2)), q, "Facts used: none" +
                f" Missing: the context does not mention the {attr[0]} of {ents[0]}.", "unknown")
    return " ".join(_shuf(rng, sents)), q, "Facts used: " + sents[0], vals[0]


# ------------------------------------------------------------------ 6. closed-book real-world questions
CLOSED_Q = ["Who wrote Hamlet?", "Who painted the Mona Lisa?", "What is the chemical symbol for gold?",
            "In which year did World War II end?", "Who developed the theory of relativity?",
            "What is the largest planet in the solar system?", "What language is spoken in Brazil?",
            "How many legs does a spider have?", "What is the boiling point of water in Celsius?",
            "Who was the first person to walk on the Moon?", "What is the tallest mountain on Earth?",
            "Which ocean is the largest?", "Who composed the Moonlight Sonata?", "What is the currency of Japan?",
            "What is the longest river in Africa?", "Who discovered penicillin?", "What gas do plants absorb?",
            "In which country are the pyramids of Giza?", "What is the square root of 144?",
            "Who invented the telephone?", "What is the hardest natural substance?",
            "What is the main ingredient of guacamole?", "Which planet is known as the Red Planet?",
            "Who is the author of Pride and Prejudice?", "What is the freezing point of water in Fahrenheit?",
            "Which element has atomic number 1?", "What is the capital of the state of California?",
            "Who founded Microsoft?", "Which company makes the iPhone?", "What sport is played at Wimbledon?",
            "How many continents are there?", "Which animal is the largest mammal?",
            "What is the national language of Germany?", "Who wrote War and Peace?",
            "What instrument has 88 keys?", "Which metal is liquid at room temperature?",
            "What is the speed of light?", "Who painted Starry Night?", "Which river flows through London?",
            "What is the largest desert in the world?", "Who was the first president of the United States?",
            "What is the primary language of Mexico?", "Which country has the largest population?",
            "What does DNA stand for?", "Who wrote The Odyssey?", "What is the smallest prime number?",
            "Which organ pumps blood?", "What is the currency of the United Kingdom?",
            "Who discovered gravity?", "In which city is the Eiffel Tower?"]


def gen_closed(rng, unanswerable=True):
    q = rng.choice(CLOSED_Q)
    if rng.random() < 0.5:
        return "(no context)", q, "Facts used: none Missing: the context is empty.", "unknown"
    ctx, _, _, _ = gen_lookup(rng, False)  # irrelevant fictional context
    return ctx, q, "Facts used: none Missing: the context does not address this question.", "unknown"


_SQUAD = None


def _squad_train():
    """SQuAD v2 TRAIN split (evaluation uses the disjoint validation split)."""
    global _SQUAD
    if _SQUAD is None:
        import re as _re

        import pandas as pd
        from huggingface_hub import hf_hub_download
        p = hf_hub_download("rajpurkar/squad_v2", "squad_v2/train-00000-of-00001.parquet", repo_type="dataset")
        df = pd.read_parquet(p)
        df = df[df["context"].str.len() < 900]
        rows = []
        for _, r in df.iterrows():
            texts = list(r["answers"]["text"])
            if texts:
                st = int(r["answers"]["answer_start"][0])
                sents = [(m.start(), m.end()) for m in _re.finditer(r"[^.!?]+[.!?]+(?=\s|$)|[^.!?]+$", r["context"])]
                sent = next((r["context"][a:b].strip() for a, b in sents if a <= st < b), None)
                if sent is None:
                    continue
                rows.append((r["context"], r["question"], sent, texts[0]))
            else:
                rows.append((r["context"], r["question"], None, None))
        _SQUAD = rows
    return _SQUAD


def gen_squad(rng, unanswerable=None):
    rows = _squad_train()
    while True:
        ctx, q, sent, ans = rows[rng.randrange(len(rows))]
        if unanswerable is None or (ans is None) == unanswerable:
            break
    if ans is None:
        return ctx, q, "Facts used: none Missing: the context does not answer this question.", "unknown"
    return ctx, q, f"Facts used: {sent}", ans


FAMILIES = {"chain": gen_chain, "order": gen_order, "rules": gen_rules,
            "arith": gen_arith, "lookup": gen_lookup}


SQUAD_UNANS = 0.5  # fraction of SQuAD items that are unanswerable


def sample(rng, p_unans=0.4, p_closed=0.05, families=None, p_squad=0.0):
    fams = families or list(FAMILIES)
    if p_squad > 0 and rng.random() < p_squad:
        ctx, q, tr, ans = gen_squad(rng, rng.random() < SQUAD_UNANS)
        return {"family": "squad", "context": ctx, "question": q, "trace": tr, "answer": ans,
                "prompt": prompt_text(ctx, q), "target": f"{tr} Answer: {ans}"}
    if rng.random() < p_closed:
        ctx, q, tr, ans = gen_closed(rng)
        fam = "closed"
    else:
        fam = rng.choice(fams)
        ctx, q, tr, ans = FAMILIES[fam](rng, rng.random() < p_unans)
    return {"family": fam, "context": ctx, "question": q, "trace": tr, "answer": ans,
            "prompt": prompt_text(ctx, q), "target": f"{tr} Answer: {ans}"}


def dataset(n, seed=0, **kw):
    rng = random.Random(seed)
    return [sample(rng, **kw) for _ in range(n)]


if __name__ == "__main__":
    for ex in dataset(12, seed=1):
        print(f"[{ex['family']}] {ex['context']}\n  Q: {ex['question']}\n  T: {ex['target']}\n")
