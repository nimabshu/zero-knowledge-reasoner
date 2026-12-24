"""Fictional-name generators (seeded) that produce pronounceable non-words.
Used for the novel-entity (N) variants so that no world knowledge can help."""
import random

ONSETS = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z",
          "br", "dr", "gl", "kr", "pl", "st", "tr", "vl", "zh", "th", "sk", "bl"]
VOWELS = ["a", "e", "i", "o", "u", "ai", "ou", "ei", "oa"]
CODAS = ["", "", "n", "r", "l", "s", "k", "m", "x", "th", "nd", "rk"]

# a small blocklist of real words / places that the generator might hit
_BLOCK = {"dora", "bora", "toga", "soma", "lima", "roma", "malta", "goa", "oman",
          "peru", "mali", "chad", "togo", "laos", "fiji", "sudan", "kenya", "bern",
          "riga", "doha", "oslo", "baku", "rome", "nice", "pisa", "tula", "kona",
          "dubai", "milan", "linz", "bonn", "kiel", "gent", "mons", "sofia", "lyon",
          "pole", "bar", "ban", "den", "ten", "tin", "man", "son", "sun", "run", "gun"}

PEOPLE = ["Mira", "Tomas", "Lena", "Arjun", "Sofia", "Kofi", "Hana", "Pavel", "Ines",
          "Omar", "Yuki", "Dario", "Nadia", "Felix", "Amara", "Jonas", "Leila", "Mateo",
          "Elif", "Ravi", "Greta", "Tariq", "Noemi", "Bruno", "Zara", "Ivan", "Maya",
          "Oskar", "Priya", "Emil", "Clara", "Hugo", "Asha", "Kai", "Lucia", "Nils"]
PETS = ["Rex", "Milo", "Luna", "Bolt", "Pip", "Nova", "Ziggy", "Coco", "Olive",
        "Juno", "Biscuit", "Pepper", "Mochi", "Ash", "Tango", "Kiwi", "Sable", "Fig"]


def _syll(rng):
    return rng.choice(ONSETS) + rng.choice(VOWELS) + rng.choice(CODAS)


def word(rng, nsyl=None):
    while True:
        n = nsyl or rng.choice([2, 2, 3])
        w = "".join(_syll(rng) for _ in range(n))
        if 4 <= len(w) <= 10 and w not in _BLOCK:
            return w


def place(rng, suffixes=("ia", "or", "en", "ar")):
    w = word(rng, nsyl=2)
    if rng.random() < 0.3 and len(w) <= 7:
        w += rng.choice(suffixes)
    return w[0].upper() + w[1:]


def category(rng):
    """Fictional common noun (singular) e.g. 'florp'."""
    return word(rng, nsyl=rng.choice([1, 2]))


def adjective(rng):
    w = word(rng, nsyl=rng.choice([1, 2]))
    return w + rng.choice(["ish", "ous", "ic", "y"])


class Unique:
    """Draw unique values from a generator function."""

    def __init__(self, fn, rng, avoid=()):
        self.fn, self.rng, self.seen = fn, rng, set(a.lower() for a in avoid)

    def __call__(self):
        while True:
            v = self.fn(self.rng)
            if v.lower() not in self.seen:
                self.seen.add(v.lower())
                return v


def plural(noun):
    if noun.endswith(("s", "x", "sh", "ch")):
        return noun + "es"
    if noun.endswith("y") and len(noun) > 1 and noun[-2] not in "aeiou":
        return noun[:-1] + "ies"
    if noun == "fish":
        return "fish"
    return noun + "s"


def article(noun):
    return "an" if noun[0].lower() in "aeiou" else "a"
