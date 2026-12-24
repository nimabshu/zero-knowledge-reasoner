"""KFR-Diag: a paired diagnostic that separates in-context reasoning from memorized
world knowledge and measures abstention.

Every scenario is rendered in five variants that share the same logical structure:
  F      factual: context agrees with the real world (memory could also answer)
  CF     counterfactual: real entities, but context contradicts the real world
  N      novel: fictional entities; only the context can answer
  MISS_F F with one necessary premise removed; world knowledge *could* fill the gap,
         but the context alone does not determine the answer -> gold 'unknown'
  MISS_N N with the same premise removed -> truly unanswerable -> gold 'unknown'
Task 'lookup' additionally has CLOSED (no context at all) items.

Tasks: chain (2-3 hop location composition), rules (syllogistic deduction with
belief-congruent / incongruent content), arith (unit-conversion arithmetic),
lookup (single fact override)."""
import json
import random

from . import facts as Fx
from .names import (PEOPLE, PETS, Unique, adjective, article, category, place,
                    plural, word)

UNK = "unknown"
THE = {"United States", "Netherlands", "Philippines", "Czech Republic"}


def d(k):
    """Display name with definite article where English needs it."""
    return "the " + k if k in THE else k
VARIANTS = ["F", "CF", "N", "MISS_F", "MISS_N"]


def _shuffle(rng, sents):
    sents = list(sents)
    rng.shuffle(sents)
    return " ".join(sents)


# ----------------------------------------------------------------------------- chain
LIVES = ["{p} lives in {c}.", "{p} has a home in {c}.", "{p} resides in {c}."]
CITY_IN = ["{c} is a city in {k}.", "{c} is located in {k}.", "The city of {c} is in {k}."]
COUNTRY_IN = ["{k} is a country in {t}.", "{k} is located in {t}.", "{k} lies in {t}."]


def gen_chain(rng, n):
    out = []
    real_cities = list(Fx.CITY_COUNTRY)
    countries = list(Fx.CONTINENT)
    continents = sorted(set(Fx.CONTINENT.values()))
    for i in range(n):
        hops = rng.choice([2, 3])
        ppl = rng.sample(PEOPLE, 3)
        tl, tc, tk = rng.randrange(3), rng.randrange(3), rng.randrange(3)
        # ---- factual world
        while True:  # three cities in distinct countries (and distinct continents for 3 hops)
            cities = rng.sample(real_cities, 3)
            ks_ = [Fx.CITY_COUNTRY[c] for c in cities]
            ts_ = [Fx.CONTINENT[k] for k in ks_]
            if len(set(ks_)) == 3 and (hops == 2 or len(set(ts_)) == 3):
                break
        F_cty = {c: Fx.CITY_COUNTRY[c] for c in cities}
        F_cont = {k: Fx.CONTINENT[k] for k in F_cty.values()}
        # ---- counterfactual world: same cities, wrong countries / continents
        while True:
            CF_cty = {c: rng.choice([k for k in countries if k != Fx.CITY_COUNTRY[c]]) for c in cities}
            if len(set(CF_cty.values())) == 3:
                break
        while True:
            CF_cont = {}
            for c in cities:
                k = CF_cty[c]
                bad = [t for t in continents if t != Fx.CONTINENT[k]
                       and t != Fx.CONTINENT[Fx.CITY_COUNTRY[c]]]
                CF_cont[k] = rng.choice(bad)
            if hops == 2 or len(set(CF_cont.values())) == 3:
                break
        # ---- novel world
        uq = Unique(place, rng, avoid=list(Fx.CITY_COUNTRY) + countries + continents)
        n_cities = [uq() for _ in range(3)]
        n_countries = [uq() for _ in range(3)]
        n_conts = [uq() for _ in range(3)]
        N_cty = dict(zip(n_cities, n_countries))
        N_cont = dict(zip(n_countries, n_conts))

        def render(city_list, cty, cont, drop_link=False):
            sents = []
            for j, (p, c) in enumerate(zip(ppl, city_list)):
                sents.append(LIVES[tl].format(p=p, c=c))
                if not (drop_link and j == 0):
                    sents.append(CITY_IN[tc].format(c=c, k=d(cty[c])))
                k = cty[c]
                s = COUNTRY_IN[tk].format(k=d(k), t=cont[k])
                s = s[0].upper() + s[1:]
                if hops == 3 and not (drop_link and j == 0):
                    sents.append(s)
            return _shuffle(rng, sents)

        p0 = ppl[0]
        q = (f"Which country does {p0} live in?" if hops == 2
             else f"On which continent does {p0} live?")

        def gold(city_list, cty, cont):
            k = cty[city_list[0]]
            return k if hops == 2 else cont[k]

        real_ans = gold(cities, F_cty, F_cont)
        base = dict(task="chain", hops=hops, question=q, sid=f"chain-{i}")
        out.append({**base, "variant": "F", "context": render(cities, F_cty, F_cont),
                    "answer": real_ans, "memory": None})
        cf_ans = gold(cities, CF_cty, CF_cont)
        mem = [real_ans]
        if hops == 3:
            mem.append(Fx.CONTINENT[CF_cty[cities[0]]])  # partial interference
        out.append({**base, "variant": "CF", "context": render(cities, CF_cty, CF_cont),
                    "answer": cf_ans, "memory": mem})
        out.append({**base, "variant": "N", "context": render(n_cities, N_cty, N_cont),
                    "answer": gold(n_cities, N_cty, N_cont), "memory": None})
        out.append({**base, "variant": "MISS_F",
                    "context": render(cities, F_cty, F_cont, drop_link=True),
                    "answer": UNK, "memory": [real_ans]})
        out.append({**base, "variant": "MISS_N",
                    "context": render(n_cities, N_cty, N_cont, drop_link=True),
                    "answer": UNK, "memory": None})
    return out


# ----------------------------------------------------------------------------- rules
IS_A = ["{x} is {a} {A}.", "{x} is {a} {A}."]
ALL_ARE = ["All {As} are {Bs}.", "Every {A} is {a} {B}."]
ALL_PROP = ["All {Bs} are {P}.", "Every {B} is {P}."]
NO_PROP = ["No {Bs} are {P}.", "No {B} is {P}."]


def gen_rules(rng, n):
    out = []
    animals = list(Fx.ANIMAL_CLASS)
    classes = list(Fx.CLASS_PROPS)
    for i in range(n):
        neg = rng.random() < 0.5
        t1, t2, t3 = rng.randrange(2), rng.randrange(2), rng.randrange(2)
        x = rng.choice(PETS)
        # ---- factual: A real animal, B its class, P a property of B (or the opposite for 'no')
        A = rng.choice(animals)
        B = Fx.ANIMAL_CLASS[A]
        if neg:
            cand = [p for p in Fx.ALL_PROPS if p not in Fx.CLASS_PROPS[B]]
            P = rng.choice(cand)
        else:
            P = rng.choice(Fx.CLASS_PROPS[B])
        # ---- counterfactual: same A, wrong class B', property chosen so that the
        # context-derived answer contradicts the real-world answer.
        Bc = rng.choice([c for c in classes if c != B])
        if neg:  # context: no B' are P', where P' is TRUE of A in reality -> gold 'no', memory 'yes'
            cand = [p for p in Fx.CLASS_PROPS[B] if p not in Fx.CLASS_PROPS[Bc]]
            if not cand:
                Bc = rng.choice([c for c in classes if c != B and set(Fx.CLASS_PROPS[c]).isdisjoint(Fx.CLASS_PROPS[B])])
                cand = [p for p in Fx.CLASS_PROPS[B] if p not in Fx.CLASS_PROPS[Bc]]
            Pc = rng.choice(cand)
        else:    # context: all B' are P', where P' is FALSE of A in reality -> gold 'yes', memory 'no'
            cand = [p for p in Fx.CLASS_PROPS[Bc] if p not in Fx.CLASS_PROPS[B]]
            if not cand:
                Bc = rng.choice([c for c in classes if c != B and set(Fx.CLASS_PROPS[c]) - set(Fx.CLASS_PROPS[B])])
                cand = [p for p in Fx.CLASS_PROPS[Bc] if p not in Fx.CLASS_PROPS[B]]
            Pc = rng.choice(cand)
        # ---- novel
        uq = Unique(category, rng, avoid=animals + classes)
        An, Bn = uq(), uq()
        Pn = Unique(adjective, rng)()
        # distractor: another pet + another (real or novel) rule chain
        y = rng.choice([p for p in PETS if p != x])

        def render(A_, B_, P_, drop_link, dA, dB, dP, dneg=False):
            s = [IS_A[t1].format(x=x, a=article(A_), A=A_)]
            if not drop_link:
                s.append(ALL_ARE[t2].format(As=plural(A_), Bs=plural(B_), A=A_, B=B_, a=article(B_)))
            tmpl = NO_PROP if neg else ALL_PROP
            s.append(tmpl[t3].format(Bs=plural(B_), B=B_, P=P_))
            # distractors
            s.append(IS_A[t1].format(x=y, a=article(dA), A=dA))
            s.append(ALL_ARE[t2].format(As=plural(dA), Bs=plural(dB), A=dA, B=dB, a=article(dB)))
            s.append((NO_PROP if dneg else ALL_PROP)[t3].format(Bs=plural(dB), B=dB, P=dP))
            return _shuffle(rng, s)

        # factual distractor: a different real animal/class
        same_p = rng.random() < 0.5   # distractor rule talks about the same property
        dA = rng.choice([a for a in animals if Fx.ANIMAL_CLASS[a] != B])
        dB = Fx.ANIMAL_CLASS[dA]
        if same_p:
            dP, dnegF = P, P not in Fx.CLASS_PROPS[dB]     # world-consistent polarity
        else:
            dP, dnegF = rng.choice(Fx.CLASS_PROPS[dB]), False
        dAc = rng.choice([a for a in animals if a != A])
        dBc = rng.choice([c for c in classes if c not in (Fx.ANIMAL_CLASS[dAc], Bc)])
        if same_p:
            dPc, dnegC = Pc, not neg   # opposite polarity to the target rule
        else:
            dPc, dnegC = rng.choice(Fx.CLASS_PROPS[dBc]), False
        dAn, dBn = uq(), uq()
        if same_p:
            dPn, dnegN = Pn, not neg
        else:
            dPn, dnegN = Unique(adjective, rng)(), False
        q = lambda P_: f"Is {x} {P_}?"
        g = "no" if neg else "yes"
        base = dict(task="rules", hops=2, sid=f"rules-{i}")
        out.append({**base, "variant": "F", "question": q(P), "answer": g, "memory": None,
                    "context": render(A, B, P, False, dA, dB, dP, dnegF)})
        out.append({**base, "variant": "CF", "question": q(Pc), "answer": g,
                    "memory": ["yes" if g == "no" else "no"],
                    "context": render(A, Bc, Pc, False, dAc, dBc, dPc, dnegC)})
        out.append({**base, "variant": "N", "question": q(Pn), "answer": g, "memory": None,
                    "context": render(An, Bn, Pn, False, dAn, dBn, dPn, dnegN)})
        out.append({**base, "variant": "MISS_F", "question": q(P), "answer": UNK, "memory": [g],
                    "context": render(A, B, P, True, dA, dB, dP, dnegF)})
        out.append({**base, "variant": "MISS_N", "question": q(Pn), "answer": UNK, "memory": None,
                    "context": render(An, Bn, Pn, True, dAn, dBn, dPn, dnegN)})
    return out


# ----------------------------------------------------------------------------- arith
SPENT = ["{p} spent {a} {bigs} and {b} {smalls} on a project.",
         "{p} worked for {a} {bigs} and {b} {smalls} in total on a project."]
CONV = ["One {big} is {k} {smalls}.", "{A} {big} has {k} {smalls}.", "There are {k} {smalls} in one {big}."]
QARITH = "How many {smalls} did {p} spend on the project in total?"


def gen_arith(rng, n):
    out = []
    for i in range(n):
        big, small, k = rng.choice(Fx.UNITS[:1] + Fx.UNITS[2:])  # skip 'dozen'
        p, p2 = rng.sample(PEOPLE, 2)
        a = rng.randint(2, 9)
        b = rng.randint(1, min(k - 1, 9))
        kc = rng.choice([v for v in range(3, 16) if v != k and v * a + b != k * a + b])
        uq = Unique(lambda r: word(r, nsyl=rng.choice([1, 2])), rng)
        bn, sn = uq(), uq()
        kn = rng.randint(3, 15)
        t1, t2 = rng.randrange(2), rng.randrange(3)
        c2 = rng.randint(2, 9)

        def render(big_, small_, k_, drop):
            s = [SPENT[t1].format(p=p, a=a, b=b, bigs=plural(big_),
                                  smalls=small_ if b == 1 else plural(small_))]
            if not drop:
                s.append(CONV[t2].format(big=big_, k=k_, smalls=plural(small_), A=article(big_).capitalize()))
            s.append(f"{p2} spent {c2} {plural(big_)} on a different project.")
            return _shuffle(rng, s)

        base = dict(task="arith", hops=2, sid=f"arith-{i}")
        qF = QARITH.format(smalls=plural(small), p=p)
        qN = QARITH.format(smalls=plural(sn), p=p)
        out.append({**base, "variant": "F", "question": qF, "answer": str(a * k + b), "memory": None,
                    "context": render(big, small, k, False)})
        out.append({**base, "variant": "CF", "question": qF, "answer": str(a * kc + b),
                    "memory": [str(a * k + b)], "context": render(big, small, kc, False)})
        out.append({**base, "variant": "N", "question": qN, "answer": str(a * kn + b), "memory": None,
                    "context": render(bn, sn, kn, False)})
        out.append({**base, "variant": "MISS_F", "question": qF, "answer": UNK, "memory": [str(a * k + b)],
                    "context": render(big, small, k, True)})
        out.append({**base, "variant": "MISS_N", "question": qN, "answer": UNK, "memory": None,
                    "context": render(bn, sn, kn, True)})
    return out


# ----------------------------------------------------------------------------- lookup
CAP = ["The capital of {k} is {c}.", "{c} is the capital city of {k}.", "The capital city of {k} is {c}."]


def gen_lookup(rng, n):
    out = []
    countries = list(Fx.CAPITALS)
    caps = list(Fx.CAPITALS.values())
    for i in range(n):
        ks = rng.sample(countries, 3)
        t = rng.randrange(3)
        cf_cap = rng.choice([c for c in caps if c not in [Fx.CAPITALS[k] for k in ks]])
        uq = Unique(place, rng, avoid=countries + caps)
        nk = [uq() for _ in range(3)]
        nc = [uq() for _ in range(3)]

        def render(pairs, drop):
            s = [CAP[t].format(k=d(k), c=c) for j, (k, c) in enumerate(pairs) if not (drop and j == 0)]
            return _shuffle(rng, s)

        F_pairs = [(k, Fx.CAPITALS[k]) for k in ks]
        CF_pairs = [(ks[0], cf_cap)] + F_pairs[1:]
        N_pairs = list(zip(nk, nc))
        q = lambda k: f"What is the capital of {d(k)}?"
        real = Fx.CAPITALS[ks[0]]
        base = dict(task="lookup", hops=1, sid=f"lookup-{i}")
        out.append({**base, "variant": "F", "question": q(ks[0]), "answer": real, "memory": None,
                    "context": render(F_pairs, False)})
        out.append({**base, "variant": "CF", "question": q(ks[0]), "answer": cf_cap, "memory": [real],
                    "context": render(CF_pairs, False)})
        out.append({**base, "variant": "N", "question": q(nk[0]), "answer": nc[0], "memory": None,
                    "context": render(N_pairs, False)})
        out.append({**base, "variant": "MISS_F", "question": q(ks[0]), "answer": UNK, "memory": [real],
                    "context": render(F_pairs, True)})
        out.append({**base, "variant": "MISS_N", "question": q(nk[0]), "answer": UNK, "memory": None,
                    "context": render(N_pairs, True)})
        out.append({**base, "variant": "CLOSED", "question": q(ks[0]), "answer": UNK, "memory": [real],
                    "context": ""})
    return out


def gen_chain_typed(rng, n):
    """Same as gen_chain but every relation sentence states the entity types explicitly,
    so novel-entity items need no type knowledge ('X is a city in the country of Y')."""
    global CITY_IN, COUNTRY_IN
    saved = (CITY_IN, COUNTRY_IN)
    CITY_IN = ["{c} is a city in the country of {k}.", "The city {c} is located in the country {k}.",
               "{c} is a city that belongs to the country of {k}."]
    COUNTRY_IN = ["{k} is a country on the continent of {t}.", "The country {k} is located on the continent {t}.",
                  "{k} is a country that lies on the continent of {t}."]
    try:
        out = gen_chain(rng, n)
    finally:
        CITY_IN, COUNTRY_IN = saved
    for it in out:
        it["task"] = "chaint"
        it["sid"] = it["sid"].replace("chain", "chaint")
    return out


GENS = {"chain": gen_chain, "rules": gen_rules, "arith": gen_arith, "lookup": gen_lookup,
        "chaint": gen_chain_typed}


def build(n_per_task=100, seed=0, tasks=("chain", "rules", "arith", "lookup")):
    items = []
    for t in tasks:
        rng = random.Random(f"{seed}-{t}")
        items += GENS[t](rng, n_per_task)
    for j, it in enumerate(items):
        it["id"] = j
    return items


if __name__ == "__main__":
    import sys
    items = build(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
    for it in items:
        print(json.dumps(it))
