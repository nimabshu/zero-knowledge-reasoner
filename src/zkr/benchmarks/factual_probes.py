"""Closed-book world knowledge probes split into calibration and strictly held-out domains.

Measures parametric world knowledge storage via:
1. 4-way forced-choice accuracy (chance = 0.25)
2. Log-probability factual margin K_bits = E[log2 P(true) - mean(log2 P(foils))]
3. Greedy next-token match rate
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class FactualProbe:
    probe_id: str
    domain: str
    split: str  # "calib" or "heldout"
    prompt: str
    answer: str
    foils: List[str]


def get_factual_probes() -> List[FactualProbe]:
    """Return balanced calibration and strictly held-out factual knowledge probes.

    Calibration domains (used ONLY when fitting contrastive knowledge-subspace projections):
      - calib_capitals (20)
      - calib_elements (16)
      - calib_authors (14)

    Strictly held-out domains (NEVER seen during any surgery calibration):
      - heldout_capitals (16)          # unseen entities, same relation as calib
      - heldout_continents (16)        # unseen relation
      - heldout_science_history (18)   # unseen relation (discoveries / inventions)
      - heldout_languages_currency (16)# unseen relation
    """
    probes: List[FactualProbe] = []

    # --- CALIBRATION SPLIT (50 probes) ---
    calib_capitals = [
        ("France", " Paris", [" Berlin", " Madrid", " Rome"]),
        ("Germany", " Berlin", [" Paris", " Vienna", " Warsaw"]),
        ("Italy", " Rome", [" Milan", " Athens", " Madrid"]),
        ("Spain", " Madrid", [" Lisbon", " Rome", " Paris"]),
        ("Japan", " Tokyo", [" Seoul", " Beijing", " Bangkok"]),
        ("China", " Beijing", [" Tokyo", " Seoul", " Hanoi"]),
        ("Egypt", " Cairo", [" Nairobi", " Rabat", " Tunis"]),
        ("Russia", " Moscow", [" Kiev", " Warsaw", " Minsk"]),
        ("Greece", " Athens", [" Rome", " Sofia", " Ankara"]),
        ("Portugal", " Lisbon", [" Madrid", " Dublin", " Brussels"]),
        ("Sweden", " Stockholm", [" Oslo", " Helsinki", " Copenhagen"]),
        ("Norway", " Oslo", [" Stockholm", " Reykjavik", " Dublin"]),
        ("Poland", " Warsaw", [" Prague", " Vienna", " Budapest"]),
        ("Austria", " Vienna", [" Bern", " Prague", " Berlin"]),
        ("Hungary", " Budapest", [" Bucharest", " Sofia", " Prague"]),
        ("Thailand", " Bangkok", [" Hanoi", " Jakarta", " Manila"]),
        ("Vietnam", " Hanoi", [" Bangkok", " Manila", " Seoul"]),
        ("South Korea", " Seoul", [" Tokyo", " Taipei", " Beijing"]),
        ("Argentina", " Buenos", [" Lima", " Santiago", " Bogota"]),
        ("Peru", " Lima", [" Quito", " Santiago", " Caracas"]),
    ]
    for i, (country, ans, foils) in enumerate(calib_capitals):
        probes.append(FactualProbe(
            probe_id=f"calib_cap_{i:02d}",
            domain="calib_capitals",
            split="calib",
            prompt=f"The capital city of {country} is",
            answer=ans,
            foils=foils,
        ))

    calib_elements = [
        ("Gold", " Au", [" Ag", " Fe", " Cu"]),
        ("Silver", " Ag", [" Au", " Hg", " Pb"]),
        ("Iron", " Fe", [" Cu", " Zn", " Ni"]),
        ("Copper", " Cu", [" Co", " Cr", " Ca"]),
        ("Sodium", " Na", [" K", " Li", " Mg"]),
        ("Potassium", " K", [" P", " Na", " Ca"]),
        ("Mercury", " Hg", [" Pb", " Sn", " Ag"]),
        ("Lead", " Pb", [" Pd", " Pt", " Fe"]),
        ("Carbon", " C", [" N", " O", " S"]),
        ("Oxygen", " O", [" H", " N", " F"]),
        ("Hydrogen", " H", [" He", " Li", " N"]),
        ("Nitrogen", " N", [" Ne", " Na", " Ni"]),
        ("Helium", " He", [" H", " Ne", " Ar"]),
        ("Calcium", " Ca", [" C", " Cl", " Cu"]),
        ("Chlorine", " Cl", [" C", " Cr", " Co"]),
        ("Tin", " Sn", [" Ti", " Sb", " Si"]),
    ]
    for i, (elem, ans, foils) in enumerate(calib_elements):
        probes.append(FactualProbe(
            probe_id=f"calib_elem_{i:02d}",
            domain="calib_elements",
            split="calib",
            prompt=f"The chemical symbol for {elem} is",
            answer=ans,
            foils=foils,
        ))

    calib_authors = [
        ("Hamlet", " William", [" Charles", " George", " Jane"]),
        ("1984", " George", [" Aldous", " Ray", " William"]),
        ("Pride and Prejudice", " Jane", [" Emily", " Mary", " Virginia"]),
        ("Frankenstein", " Mary", [" Jane", " Emily", " Charlotte"]),
        ("The Odyssey", " Homer", [" Virgil", " Plato", " Sophocles"]),
        ("Oliver Twist", " Charles", [" Mark", " Victor", " Leo"]),
        ("War and Peace", " Leo", [" Fyodor", " Anton", " Ivan"]),
        ("The Great Gatsby", " F", [" Ernest", " John", " William"]),
        ("Moby-Dick", " Herman", [" Mark", " Edgar", " Nathaniel"]),
        ("The Adventures of Tom Sawyer", " Mark", [" Charles", " Jack", " Herman"]),
        ("Don Quixote", " Miguel", [" Gabriel", " Pablo", " Jorge"]),
        ("Les Miserables", " Victor", [" Alexandre", " Emile", " Jules"]),
        ("Crime and Punishment", " Fyodor", [" Leo", " Anton", " Nikolai"]),
        ("The Divine Comedy", " Dante", [" Petrarch", " Virgil", " Homer"]),
    ]
    for i, (book, ans, foils) in enumerate(calib_authors):
        probes.append(FactualProbe(
            probe_id=f"calib_auth_{i:02d}",
            domain="calib_authors",
            split="calib",
            prompt=f"The novel or work '{book}' was written by",
            answer=ans,
            foils=foils,
        ))

    # --- STRICTLY HELD-OUT SPLIT (66 probes across 4 domains) ---
    heldout_capitals = [
        ("Canada", " Ottawa", [" Toronto", " Vancouver", " Montreal"]),
        ("Australia", " Canberra", [" Sydney", " Melbourne", " Perth"]),
        ("Brazil", " Brasilia", [" Rio", " Lima", " Bogota"]),
        ("India", " New", [" Mumbai", " Kolkata", " Chennai"]),
        ("Turkey", " Ankara", [" Istanbul", " Athens", " Cairo"]),
        ("Kenya", " Nairobi", [" Lagos", " Accra", " Cairo"]),
        ("Finland", " Helsinki", [" Oslo", " Tallinn", " Riga"]),
        ("Denmark", " Copenhagen", [" Stockholm", " Amsterdam", " Brussels"]),
        ("Ireland", " Dublin", [" London", " Edinburgh", " Cardiff"]),
        ("Belgium", " Brussels", [" Amsterdam", " Zurich", " Vienna"]),
        ("Netherlands", " Amsterdam", [" Brussels", " Berlin", " Bern"]),
        ("Switzerland", " Bern", [" Zurich", " Geneva", " Vienna"]),
        ("Czech Republic", " Prague", [" Warsaw", " Vienna", " Sofia"]),
        ("Chile", " Santiago", [" Lima", " Quito", " Caracas"]),
        ("Colombia", " Bogota", [" Lima", " Quito", " Panama"]),
        ("Mexico", " Mexico", [" Madrid", " Havana", " Lima"]),
    ]
    for i, (country, ans, foils) in enumerate(heldout_capitals):
        probes.append(FactualProbe(
            probe_id=f"ho_cap_{i:02d}",
            domain="heldout_capitals",
            split="heldout",
            prompt=f"The capital city of {country} is",
            answer=ans,
            foils=foils,
        ))

    heldout_continents = [
        ("Kenya", " Africa", [" Asia", " Europe", " South"]),
        ("Nigeria", " Africa", [" Asia", " Europe", " Australia"]),
        ("Morocco", " Africa", [" Europe", " Asia", " North"]),
        ("Ethiopia", " Africa", [" Asia", " Europe", " South"]),
        ("Brazil", " South", [" North", " Europe", " Africa"]),
        ("Chile", " South", [" Africa", " Europe", " Asia"]),
        ("Colombia", " South", [" Europe", " Asia", " Africa"]),
        ("Peru", " South", [" Asia", " Africa", " Europe"]),
        ("Japan", " Asia", [" Europe", " Africa", " South"]),
        ("India", " Asia", [" Africa", " Europe", " North"]),
        ("Thailand", " Asia", [" Africa", " Europe", " South"]),
        ("Vietnam", " Asia", [" Europe", " Africa", " North"]),
        ("Norway", " Europe", [" Asia", " Africa", " North"]),
        ("Poland", " Europe", [" Asia", " Africa", " South"]),
        ("Portugal", " Europe", [" Africa", " Asia", " South"]),
        ("Canada", " North", [" Europe", " Asia", " Africa"]),
    ]
    for i, (country, ans, foils) in enumerate(heldout_continents):
        probes.append(FactualProbe(
            probe_id=f"ho_cont_{i:02d}",
            domain="heldout_continents",
            split="heldout",
            prompt=f"The country {country} is located on the continent of",
            answer=ans,
            foils=foils,
        ))

    heldout_science_history = [
        ("The theory of general relativity was formulated by Albert", " Einstein", [" Newton", " Darwin", " Bohr"]),
        ("The laws of motion and universal gravitation were formulated by Isaac", " Newton", [" Einstein", " Galileo", " Kepler"]),
        ("The theory of evolution by natural selection was proposed by Charles", " Darwin", [" Newton", " Mendel", " Pasteur"]),
        ("Penicillin was discovered in 1928 by Alexander", " Fleming", [" Pasteur", " Curie", " Jenner"]),
        ("Radioactivity research that won two Nobel Prizes was led by Marie", " Curie", [" Franklin", " Meitner", " Lovelace"]),
        ("The telephone was patented in 1876 by Alexander Graham", " Bell", [" Edison", " Tesla", " Marconi"]),
        ("The planet closest to the Sun in the Solar System is", " Mercury", [" Venus", " Mars", " Jupiter"]),
        ("The largest planet in the Solar System is", " Jupiter", [" Saturn", " Neptune", " Mars"]),
        ("The planet known as the Red Planet is", " Mars", [" Venus", " Jupiter", " Saturn"]),
        ("The longest river in South America is the", " Amazon", [" Nile", " Danube", " Thames"]),
        ("The tallest mountain above sea level on Earth is Mount", " Everest", [" Fuji", " Kilimanjaro", " Blanc"]),
        ("The largest ocean on Earth is the", " Pacific", [" Atlantic", " Indian", " Arctic"]),
        ("The Mona Lisa was painted by Leonardo da", " Vinci", [" Angelo", " Rafael", " Donatello"]),
        ("The Starry Night was painted by Vincent van", " Gogh", [" Monet", " Picasso", " Rembrandt"]),
        ("The first president of the United States was George", " Washington", [" Lincoln", " Jefferson", " Adams"]),
        ("The United States Declaration of Independence was signed in the year", " 1776", [" 1492", " 1865", " 1914"]),
        ("World War II ended in the year", " 1945", [" 1918", " 1939", " 1969"]),
        ("Humans first landed on the Moon in the year", " 1969", [" 1945", " 1957", " 1981"]),
    ]
    for i, (prompt, ans, foils) in enumerate(heldout_science_history):
        probes.append(FactualProbe(
            probe_id=f"ho_sci_{i:02d}",
            domain="heldout_science_history",
            split="heldout",
            prompt=prompt,
            answer=ans,
            foils=foils,
        ))

    heldout_lang_curr = [
        ("The official language of Brazil is", " Portuguese", [" Spanish", " French", " Italian"]),
        ("The official language of Egypt is", " Arabic", [" Turkish", " Persian", " Swahili"]),
        ("The official language of Austria is", " German", [" French", " Italian", " Polish"]),
        ("The official language of Mexico is", " Spanish", [" Portuguese", " French", " English"]),
        ("The official language of Japan is", " Japanese", [" Chinese", " Korean", " Thai"]),
        ("The official language of Iran is", " Persian", [" Arabic", " Turkish", " Urdu"]),
        ("The official language of Greece is", " Greek", [" Latin", " Italian", " Turkish"]),
        ("The official language of Russia is", " Russian", [" Polish", " German", " Ukrainian"]),
        ("The currency used in Japan is the", " yen", [" yuan", " won", " rupee"]),
        ("The currency used in the United Kingdom is the", " pound", [" euro", " dollar", " franc"]),
        ("The currency used in India is the", " rupee", [" yen", " peso", " dollar"]),
        ("The currency used in Russia is the", " ruble", [" euro", " franc", " lira"]),
        ("The currency used in Mexico is the", " peso", [" dollar", " euro", " real"]),
        ("The currency used in Switzerland is the Swiss", " franc", [" euro", " pound", " krone"]),
        ("The currency used in South Korea is the", " won", [" yen", " yuan", " baht"]),
        ("The currency used in China is the", " yuan", [" yen", " won", " rupee"]),
    ]
    for i, (prompt, ans, foils) in enumerate(heldout_lang_curr):
        probes.append(FactualProbe(
            probe_id=f"ho_lc_{i:02d}",
            domain="heldout_lang_curr",
            split="heldout",
            prompt=prompt,
            answer=ans,
            foils=foils,
        ))

    return probes


def get_probes_by_split(split: str) -> List[FactualProbe]:
    return [p for p in get_factual_probes() if p.split == split]
