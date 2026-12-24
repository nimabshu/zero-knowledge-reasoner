"""Real-world fact tables used to build factual (F) / counterfactual (CF) variants
and closed-book knowledge probes. Only widely known, unambiguous facts with
single-word answers where possible."""

CAPITALS = {
    "France": "Paris", "Germany": "Berlin", "Italy": "Rome", "Spain": "Madrid",
    "Portugal": "Lisbon", "Japan": "Tokyo", "China": "Beijing", "Russia": "Moscow",
    "Egypt": "Cairo", "Kenya": "Nairobi", "Canada": "Ottawa", "Peru": "Lima",
    "Chile": "Santiago", "Australia": "Canberra", "Greece": "Athens", "Turkey": "Ankara",
    "Poland": "Warsaw", "Sweden": "Stockholm", "Norway": "Oslo", "Finland": "Helsinki",
    "Denmark": "Copenhagen", "Ireland": "Dublin", "Austria": "Vienna", "Hungary": "Budapest",
    "Netherlands": "Amsterdam", "Belgium": "Brussels", "Thailand": "Bangkok",
    "Vietnam": "Hanoi", "Indonesia": "Jakarta", "Philippines": "Manila",
    "South Korea": "Seoul", "Iran": "Tehran", "Iraq": "Baghdad", "Saudi Arabia": "Riyadh",
    "Pakistan": "Islamabad", "Nigeria": "Abuja", "Morocco": "Rabat", "Cuba": "Havana",
    "Romania": "Bucharest", "Bulgaria": "Sofia", "Serbia": "Belgrade", "Croatia": "Zagreb",
    "Venezuela": "Caracas", "Ecuador": "Quito", "Afghanistan": "Kabul",
    "Bangladesh": "Dhaka", "Nepal": "Kathmandu", "Ghana": "Accra", "Senegal": "Dakar",
    "Uganda": "Kampala", "Zimbabwe": "Harare", "Libya": "Tripoli", "Tunisia": "Tunis",
    "Algeria": "Algiers", "Syria": "Damascus", "Lebanon": "Beirut", "Jordan": "Amman",
    "Qatar": "Doha", "New Zealand": "Wellington", "Iceland": "Reykjavik",
    "Estonia": "Tallinn", "Latvia": "Riga", "Lithuania": "Vilnius",
    "Czech Republic": "Prague", "Switzerland": "Bern",
}

CONTINENT = {
    "France": "Europe", "Germany": "Europe", "Italy": "Europe", "Spain": "Europe",
    "Portugal": "Europe", "Poland": "Europe", "Netherlands": "Europe", "Belgium": "Europe",
    "Switzerland": "Europe", "Sweden": "Europe", "Norway": "Europe", "Greece": "Europe",
    "Austria": "Europe", "Ireland": "Europe",
    "Japan": "Asia", "China": "Asia", "India": "Asia", "South Korea": "Asia",
    "Pakistan": "Asia", "Bangladesh": "Asia", "Thailand": "Asia", "Vietnam": "Asia",
    "Egypt": "Africa", "Morocco": "Africa", "Nigeria": "Africa", "Kenya": "Africa",
    "South Africa": "Africa", "Ghana": "Africa",
    "Canada": "North America", "United States": "North America", "Mexico": "North America",
    "Colombia": "South America", "Chile": "South America", "Argentina": "South America",
    "Brazil": "South America", "Peru": "South America",
}

# Non-capital cities -> country (country must be in CONTINENT)
CITY_COUNTRY = {
    "Lyon": "France", "Marseille": "France", "Munich": "Germany", "Hamburg": "Germany",
    "Milan": "Italy", "Naples": "Italy", "Barcelona": "Spain", "Seville": "Spain",
    "Porto": "Portugal", "Osaka": "Japan", "Kyoto": "Japan", "Shanghai": "China",
    "Shenzhen": "China", "Mumbai": "India", "Kolkata": "India", "Toronto": "Canada",
    "Vancouver": "Canada", "Chicago": "United States", "Houston": "United States",
    "Krakow": "Poland", "Rotterdam": "Netherlands", "Antwerp": "Belgium",
    "Zurich": "Switzerland", "Geneva": "Switzerland", "Gothenburg": "Sweden",
    "Bergen": "Norway", "Alexandria": "Egypt", "Casablanca": "Morocco", "Lagos": "Nigeria",
    "Mombasa": "Kenya", "Johannesburg": "South Africa", "Durban": "South Africa",
    "Guadalajara": "Mexico", "Monterrey": "Mexico", "Medellin": "Colombia",
    "Valparaiso": "Chile", "Cordoba": "Argentina", "Busan": "South Korea",
    "Karachi": "Pakistan", "Lahore": "Pakistan", "Thessaloniki": "Greece",
    "Salzburg": "Austria", "Sapporo": "Japan", "Rio de Janeiro": "Brazil",
}

# Animal -> class ; class -> list of adjective properties that hold for the class
ANIMAL_CLASS = {
    "dog": "mammal", "cat": "mammal", "horse": "mammal", "cow": "mammal",
    "whale": "mammal", "bat": "mammal", "rabbit": "mammal", "lion": "mammal",
    "eagle": "bird", "sparrow": "bird", "penguin": "bird", "owl": "bird",
    "parrot": "bird", "duck": "bird",
    "snake": "reptile", "lizard": "reptile", "crocodile": "reptile", "turtle": "reptile",
    "salmon": "fish", "shark": "fish", "trout": "fish", "tuna": "fish",
    "ant": "insect", "bee": "insect", "beetle": "insect", "butterfly": "insect",
}
CLASS_PROPS = {
    "mammal": ["warm-blooded"],
    "bird": ["warm-blooded", "feathered"],
    "reptile": ["cold-blooded", "scaly"],
    "fish": ["cold-blooded", "scaly"],
    "insect": ["cold-blooded", "six-legged"],
}
ALL_PROPS = ["warm-blooded", "cold-blooded", "feathered", "scaly", "six-legged"]
# properties that are mutually exclusive in the real world (used for 'no' rules)
PROP_OPPOSITE = {"warm-blooded": "cold-blooded", "cold-blooded": "warm-blooded"}

# Definitional unit conversions (world-true). (big unit, small unit, factor)
UNITS = [
    ("week", "day", 7), ("dozen", "egg", 12), ("hour", "minute", 60),
    ("year", "month", 12), ("day", "hour", 24), ("minute", "second", 60),
    ("decade", "year", 10), ("century", "year", 100),
]
