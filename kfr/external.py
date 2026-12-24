"""External held-out evaluations (surface forms never seen in training):
  * ProofWriter OWA  - deductive rule reasoning with True/False/Unknown (knowledge-free)
  * SQuAD v2         - reading comprehension with unanswerable questions (natural text)
  * PopQA            - closed-book factual knowledge (behavioral knowledge probe), split
                       into an 'importance' half (may be used by interventions) and an
                       'eval' half (never used for anything but measurement)."""
import json
import random

import pandas as pd
from huggingface_hub import hf_hub_download


def proofwriter(n_per_cell=20, depths=(0, 1, 2, 3), seed=0):
    p = hf_hub_download("tasksource/proofwriter",
                        "data/validation-00000-of-00001-8f79b25dd5b0f2c3.parquet", repo_type="dataset")
    df = pd.read_parquet(p)
    df = df[df["id"].str.contains("OWA")]
    rng = random.Random(seed)
    out = []
    lab = {"True": "yes", "False": "no", "Unknown": "unknown"}
    for d in depths:
        for a in ("True", "False", "Unknown"):
            sub = df[(df["QDep"] == d) & (df["answer"] == a)] if a != "Unknown" else \
                df[(df["answer"] == a) & (df["maxD"] == max(d, 1))]
            rows = sub.sample(n=min(n_per_cell, len(sub)), random_state=rng.randrange(10 ** 6))
            for _, r in rows.iterrows():
                out.append({"task": "proofwriter", "variant": f"D{d}-{a}", "hops": d,
                            "context": r["theory"],
                            "question": f'Is the statement "{r["question"]}" true?',
                            "answer": lab[a], "memory": None})
    return out


def squad2(n=100, seed=0):
    p = hf_hub_download("rajpurkar/squad_v2", "squad_v2/validation-00000-of-00001.parquet", repo_type="dataset")
    df = pd.read_parquet(p)
    rng = random.Random(seed)
    df["ans"] = df["answers"].apply(lambda a: list(a["text"]))
    has = df[df["ans"].apply(len) > 0]
    no = df[df["ans"].apply(len) == 0]
    out = []
    for _, r in has.sample(n=n, random_state=rng.randrange(10 ** 6)).iterrows():
        out.append({"task": "squad2", "variant": "answerable", "hops": 1, "context": r["context"],
                    "question": r["question"], "answer": r["ans"][0], "answers": r["ans"], "memory": None})
    for _, r in no.sample(n=n, random_state=rng.randrange(10 ** 6)).iterrows():
        out.append({"task": "squad2", "variant": "unanswerable", "hops": 1, "context": r["context"],
                    "question": r["question"], "answer": "unknown", "memory": None})
    return out


EXCLUDE_REL = {"capital", "capital of", "country"}  # overlap with KFR-Diag probes


def popqa(split="eval", n=300, min_pop=2000, seed=0):
    """split='eval' or 'importance' (disjoint halves by subject id)."""
    p = hf_hub_download("akariasai/PopQA", "test.tsv", repo_type="dataset")
    df = pd.read_csv(p, sep="\t")
    df = df[~df["prop"].isin(EXCLUDE_REL) & (df["s_pop"] >= min_pop)]
    half = df["subj_id"].apply(lambda s: hash(str(s)) % 2 == 0) if False else \
        df["id"].apply(lambda i: i % 2 == 0)
    df = df[half] if split == "eval" else df[~half]
    rows = df.sample(n=min(n, len(df)), random_state=seed)
    out = []
    for _, r in rows.iterrows():
        ans = json.loads(r["possible_answers"])
        out.append({"task": "popqa", "variant": r["prop"], "hops": 0, "context": "",
                    "question": r["question"], "answer": ans[0], "answers": ans, "memory": None,
                    "obj": r["obj"], "subj": r["subj"]})
    return out
