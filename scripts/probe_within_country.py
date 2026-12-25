"""Within-country capital probe: the specific fact, not geographic association.

The 10-way capital probe draws distractors from OTHER countries, so a model that only knows
"Bern is a Swiss city" (coarse association) passes it. Here each country's candidates are its
capital and four well-known non-capital cities of the SAME country, so only knowledge of which
city is the capital can win. Countries with contested, multiple or recently renamed capitals,
and capitals copyable from the country name (Mexico City), are left out. Former capitals among
the distractors (Sydney is not one; Melbourne, Kyoto, Rio, Lagos, Krakow are) are noted, not
removed: the question is the current capital.

Scores: raw = log p(city | "The capital of X is"); freq = raw minus log p(city | "Last year I
visited"), which removes word frequency (Sydney is a likelier word than Canberra anywhere) without
removing "capital-ness"; cross = raw minus the city's mean score under the other countries'
capital prompts (removes capital-ness too, so it understates the base model: reported only for
completeness). Chance 0.2.

Usage: python scripts/probe_within_country.py --models base=Qwen/Qwen2.5-0.5B-Instruct ...
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from probe_calibrated import score_matrix  # noqa: E402
from kfr.device import DEVICE  # noqa: E402

CITIES = {  # country: (capital, [four non-capital cities])
    "Switzerland": ("Bern", ["Zurich", "Geneva", "Basel", "Lausanne"]),
    "Australia": ("Canberra", ["Sydney", "Melbourne", "Brisbane", "Perth"]),
    "Canada": ("Ottawa", ["Toronto", "Montreal", "Vancouver", "Calgary"]),
    "the United States": ("Washington", ["New York", "Los Angeles", "Chicago", "Houston"]),
    "Germany": ("Berlin", ["Munich", "Hamburg", "Frankfurt", "Cologne"]),
    "France": ("Paris", ["Lyon", "Marseille", "Nice", "Toulouse"]),
    "Italy": ("Rome", ["Milan", "Naples", "Venice", "Bologna"]),
    "Spain": ("Madrid", ["Barcelona", "Seville", "Valencia", "Bilbao"]),
    "Japan": ("Tokyo", ["Osaka", "Kyoto", "Yokohama", "Nagoya"]),
    "China": ("Beijing", ["Shanghai", "Guangzhou", "Shenzhen", "Chengdu"]),
    "India": ("New Delhi", ["Mumbai", "Bangalore", "Kolkata", "Chennai"]),
    "Brazil": ("Brasília", ["São Paulo", "Rio de Janeiro", "Salvador", "Recife"]),
    "Turkey": ("Ankara", ["Istanbul", "Izmir", "Antalya", "Bursa"]),
    "Russia": ("Moscow", ["Saint Petersburg", "Novosibirsk", "Kazan", "Yekaterinburg"]),
    "the United Kingdom": ("London", ["Manchester", "Birmingham", "Liverpool", "Glasgow"]),
    "the Netherlands": ("Amsterdam", ["Rotterdam", "Utrecht", "Eindhoven", "Groningen"]),
    "New Zealand": ("Wellington", ["Auckland", "Christchurch", "Hamilton", "Dunedin"]),
    "Nigeria": ("Abuja", ["Lagos", "Kano", "Ibadan", "Port Harcourt"]),
    "Pakistan": ("Islamabad", ["Karachi", "Lahore", "Faisalabad", "Peshawar"]),
    "Vietnam": ("Hanoi", ["Ho Chi Minh City", "Da Nang", "Haiphong", "Hue"]),
    "Morocco": ("Rabat", ["Casablanca", "Marrakesh", "Fez", "Tangier"]),
    "Egypt": ("Cairo", ["Alexandria", "Giza", "Luxor", "Aswan"]),
    "Poland": ("Warsaw", ["Krakow", "Gdansk", "Wroclaw", "Poznan"]),
    "South Korea": ("Seoul", ["Busan", "Incheon", "Daegu", "Gwangju"]),
    "Argentina": ("Buenos Aires", ["Córdoba", "Rosario", "Mendoza", "La Plata"]),
    "Saudi Arabia": ("Riyadh", ["Jeddah", "Mecca", "Medina", "Dammam"]),
    "Tanzania": ("Dodoma", ["Dar es Salaam", "Arusha", "Mwanza", "Zanzibar"]),
    "Ecuador": ("Quito", ["Guayaquil", "Cuenca", "Ambato", "Manta"]),
    "Kenya": ("Nairobi", ["Mombasa", "Kisumu", "Nakuru", "Eldoret"]),
    "Norway": ("Oslo", ["Bergen", "Trondheim", "Stavanger", "Tromsø"]),
    "Sweden": ("Stockholm", ["Gothenburg", "Malmö", "Uppsala", "Västerås"]),
    "Austria": ("Vienna", ["Salzburg", "Graz", "Innsbruck", "Linz"]),
    "Ireland": ("Dublin", ["Cork", "Galway", "Limerick", "Waterford"]),
    "Portugal": ("Lisbon", ["Porto", "Braga", "Coimbra", "Faro"]),
    "Greece": ("Athens", ["Thessaloniki", "Patras", "Heraklion", "Larissa"]),
    "Belgium": ("Brussels", ["Antwerp", "Ghent", "Bruges", "Liège"]),
    "the Philippines": ("Manila", ["Cebu City", "Davao City", "Zamboanga", "Baguio"]),
}


def run(model, tok):
    countries = list(CITIES)
    prompts = [f"The capital of {k} is" for k in countries]
    cands, groups = [], []
    for k in countries:
        cap, others = CITIES[k]
        groups.append(list(range(len(cands), len(cands) + 5)))  # capital first
        cands += [cap] + others
    S = score_matrix(model, tok, prompts, cands)
    N = score_matrix(model, tok, ["Last year I visited"], cands)[0]
    prior = (S.sum(0, keepdim=True) - S) / (S.shape[0] - 1)
    cal = S - prior
    fq = S - N[None]
    raw_ok = [int(max(g, key=lambda j: S[i, j].item()) == g[0]) for i, g in enumerate(groups)]
    fq_ok = [int(max(g, key=lambda j: fq[i, j].item()) == g[0]) for i, g in enumerate(groups)]
    cal_ok = [int(max(g, key=lambda j: cal[i, j].item()) == g[0]) for i, g in enumerate(groups)]
    # coarse association: does the country raise its own five cities above other countries' cities?
    own = [cal[i, g].mean().item() for i, g in enumerate(groups)]
    other = [torch.cat([cal[i, h] for h in groups if h is not g]).mean().item() for i, g in enumerate(groups)]
    return {"within_raw": round(sum(raw_ok) / len(raw_ok), 3), "within_freq": round(sum(fq_ok) / len(fq_ok), 3),
            "within_cross": round(sum(cal_ok) / len(cal_ok), 3),
            "assoc_gap": round(sum(o - t for o, t in zip(own, other)) / len(own), 3),
            "chance": 0.2, "n": len(countries),
            "per_country": {k: [raw_ok[i], fq_ok[i], cal_ok[i]] for i, k in enumerate(countries)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="tag=path_or_hub_id")
    ap.add_argument("--out", default="results/probe_within_country")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    os.makedirs(args.out, exist_ok=True)
    for spec in args.models:
        tag, path = spec.split("=", 1)
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(DEVICE).eval()
        res = {"model": path, **run(model, tok), "seconds": round(time.time() - t0, 1)}
        json.dump(res, open(os.path.join(args.out, f"{tag}.json"), "w"), indent=1)
        print("WITHIN", tag, json.dumps({k: v for k, v in res.items() if k not in ("model", "per_country")}), flush=True)
        del model


if __name__ == "__main__":
    main()
