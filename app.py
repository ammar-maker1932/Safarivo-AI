from difflib import get_close_matches
import math
import os
import pickle
import re

from flask import Flask, jsonify, render_template, request
import pandas as pd

app = Flask(__name__)

# Load trained intent model
with open("assets/intent_model.pkl", "rb") as file:
    intent_model = pickle.load(file)

# Load trained ML budget estimator if present
budget_estimator_bundle = None
if os.path.exists("assets/budget_estimator.pkl"):
    with open("assets/budget_estimator.pkl", "rb") as file:
        budget_estimator_bundle = pickle.load(file)

# Load tour packages
packages = pd.read_csv("dataset/tour_packages.csv")

# Conversation memory per session
sessions = {}

DESTINATIONS = ["hunza", "skardu", "naran", "swat", "murree"]

DESTINATION_ALIASES = {
    "Hunza": [
        "hunza", "hunza valley", "karimabad", "attabad", "passu", "gilgit", "hnza"
    ],
    "Skardu": [
        "skardu", "skardu valley", "shangrila", "deosai", "shigar", "khaplu", "skardoo"
    ],
    "Naran": [
        "naran", "kaghan", "naran kaghan", "saiful muluk", "babusar", "naraan"
    ],
    "Swat": [
        "swat", "swat valley", "kalam", "malam jabba", "mingora", "bahrain", "swaat"
    ],
    "Murree": [
        "murree", "muree", "murre", "patriata", "ayubia", "nathia gali", "galiyat", "bhurban"
    ],
}

DESTINATION_HIGHLIGHTS = {
    "Hunza": "Snow-capped peaks, Attabad Lake, Baltit Fort & scenic mountain trails",
    "Skardu": "Dramatic valleys, Shangrila Lake, Deosai Plains & starry camping",
    "Naran": "Lush alpine meadows, Saif-ul-Muluk Lake & refreshing river views",
    "Swat": "Switzerland of the East — Malam Jabba, Kalam pine forests & waterfalls",
    "Murree": "Quick, budget-friendly hill getaway with pine walks & chairlifts",
}

CITY_ALIASES = {
    "Islamabad": ["islamabad", "isb"],
    "Rawalpindi": ["rawalpindi", "rwp", "pindi"],
    "Lahore": ["lahore", "lhr"],
    "Karachi": ["karachi", "khi"],
    "Peshawar": ["peshawar", "psh"],
    "Faisalabad": ["faisalabad", "fsd"],
    "Multan": ["multan"],
    "Abbottabad": ["abbottabad", "atd"],
    "Sialkot": ["sialkot"],
    "Quetta": ["quetta"],
    "Gujranwala": ["gujranwala"],
    "Bahawalpur": ["bahawalpur"],
    "Hyderabad": ["hyderabad"],
    "Muzaffarabad": ["muzaffarabad"],
}

INTEREST_ALIASES = {
    "hiking": [
        "hiking", "hike", "trekking", "trek", "mountain trails", "climbing", "trails"
    ],
    "adventure": [
        "adventure", "adventurous", "thrill", "thrilling", "outdoor activities",
        "outdoor adventures", "zipline", "rafting", "jeep", "snowfall", "snow",
        "road trip", "road trips"
    ],
    "camping": [
        "camping", "camp", "campfire", "bonfire", "tent", "under stars"
    ],
    "nature": [
        "nature", "natural", "scenery", "scenic", "greenery", "lakes", "lake",
        "mountains", "mountain", "valley", "valleys", "waterfalls", "waterfall",
        "river", "peaceful", "relaxing", "quiet", "outdoors"
    ],
    "sightseeing": [
        "sightseeing", "sight seeing", "exploring", "tourist spots",
        "photography", "photographs", "photos", "historical", "history",
        "culture", "views", "viewpoints"
    ],
}

ONES_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}

TENS_WORDS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

UNIT_MULTIPLIERS = {
    "k": 1000,
    "thousand": 1000,
    "lakh": 100000,
    "lac": 100000,
    "lacs": 100000,
    "lakhs": 100000,
    "million": 1000000,
}

SAMPLE_ITINERARIES = {
    "Hunza": [
        "Arrival & Scenic Drive along Karakoram Highway, evening view at Rakaposhi Viewpoint.",
        "Explore Karimabad: Baltit Fort, Altit Fort, Eagle's Nest sunset viewpoint.",
        "Day trip to Attabad Lake (boating), Hussaini Suspension Bridge & Passu Cones.",
        "Hike to Borith Lake or Hopper Glacier viewpoint, local apricot & walnut market walk.",
        "Relaxing morning in Hunza Valley, souvenir shopping & comfortable return journey.",
    ],
    "Skardu": [
        "Arrival in Skardu Valley, visit Upper Kachura & Lower Kachura (Shangrila) Lakes.",
        "Explore Shigar Valley, Shigar Fort & Sarfaranga Cold Desert sunset.",
        "Full-day excursion to Deosai National Park (Sheosar Lake & wildlife spotting).",
        "Hike to Kharpocho Fort & Manthoka Waterfall, lakeside bonfire & camping evening.",
        "Morning riverside walk along the Indus & scenic departure back home.",
    ],
    "Naran": [
        "Arrive in Naran Valley via Balakot & Kaghan, evening riverside stroll & bazaar.",
        "Jeep ride & hike to Lake Saif-ul-Muluk with photography & boating.",
        "Drive to Lulusar Lake & Babusar Top, enjoy alpine scenery & mountain air.",
        "Visit Batakundi & Lalazar meadows for hiking & picnic before return.",
    ],
    "Swat": [
        "Arrival in Mingora/Fizagat, visit Swat Museum & riverside evening walk.",
        "Full day in Malam Jabba: chairlift, zipline adventure & pine forest trails.",
        "Travel to Kalam Valley, explore Ushu Forest & Mahodand Lake.",
        "Morning waterfall walk in Bahrain, local handicrafts & return trip.",
    ],
    "Murree": [
        "Arrive in Murree, walk along Mall Road & enjoy sunset at Kashmir Point.",
        "Visit Patriata (New Murree) chairlift/cable car & Ayubia Pipeline Track hike.",
        "Morning coffee in Nathia Gali, Mukshpuri/Miranjani nature trail & return.",
    ],
}


def get_memory(session_id):
    if session_id not in sessions:
        sessions[session_id] = {
            "destination": None,
            "budget": None,
            "travellers": None,
            "duration": None,
            "starting_city": None,
            "interests": [],
            "retries": {},
            "last_question": None,
        }
    return sessions[session_id]


def parse_number_phrase(phrase):
    """Convert English number words (e.g. 'fifty five', 'one', 'two') to an int."""
    tokens = re.findall(r"[a-z]+", phrase.lower())
    if not tokens:
        return None

    total = 0
    current = 0
    matched_any = False
    for tok in tokens:
        if tok in ONES_WORDS:
            current += ONES_WORDS[tok]
            matched_any = True
        elif tok in TENS_WORDS:
            current += TENS_WORDS[tok]
            matched_any = True
        elif tok == "hundred":
            current = max(current, 1) * 100
            matched_any = True
        elif tok == "and":
            continue
        else:
            break

    if not matched_any:
        return None
    total += current
    return total


def extract_destination(text):
    text_lower = text.lower()

    for canonical, aliases in DESTINATION_ALIASES.items():
        for alias in aliases:
            if re.search(r"\b" + re.escape(alias) + r"\b", text_lower):
                return canonical

    # Fuzzy fallback for minor typos (e.g. "hunzza", "skarddu")
    words = re.findall(r"[a-z]{4,}", text_lower)
    for word in words:
        matches = get_close_matches(word, DESTINATIONS, n=1, cutoff=0.8)
        if matches:
            return matches[0].title()

    return None


def extract_budget(text, expected=None, travellers=None):
    cleaned = text.lower().replace(",", "").strip()
    cleaned = re.sub(r"(\d)\s+(\d{3})\b", r"\1\2", cleaned)

    # 1. Word-based budget like "fifty thousand", "1.5 lakh", "two lac"
    word_unit_pattern = re.search(
        r"\b((?:(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
        r"fifteen|twenty|thirty|forty|fourty|fifty|sixty|seventy|eighty|ninety|"
        r"hundred|\s)+))\s*(k|thousand|lakhs?|lacs?|million)\b",
        cleaned,
    )
    if word_unit_pattern:
        base = parse_number_phrase(word_unit_pattern.group(1))
        unit = word_unit_pattern.group(2)
        if base is not None and base > 0:
            return int(base * UNIT_MULTIPLIERS[unit])

    # 2. Numeric patterns with explicit budget keywords, units, or currency
    patterns = [
        r"(?:budget|spend|afford|have|got|within|around|about|roughly|under|below|max|maximum|upto|up to|pay|more than)"
        r"\D{0,25}(\d+(?:\.\d+)?)\s*(k|thousand|lakhs?|lacs?|million)?",
        r"(\d+(?:\.\d+)?)\s*(k|thousand|lakhs?|lacs?|million)(?:\s*(?:rupees?|rs\.?|pkr))?",
        r"(?:rs\.?|pkr|rupees?)\s*(\d+(?:\.\d+)?)\s*(k|thousand|lakhs?|lacs?|million)?",
        r"(\d+(?:\.\d+)?)\s*(?:rs\.?|pkr|rupees?)\b",
    ]

    for pattern in patterns:
        match = re.search(pattern, cleaned)
        if match:
            number = float(match.group(1))
            unit = match.group(2) if len(match.groups()) >= 2 else None
            if unit and unit in UNIT_MULTIPLIERS:
                number *= UNIT_MULTIPLIERS[unit]
            return int(number)

    # 3. Bare or softly phrased number when bot is expecting budget
    if expected == "budget":
        trimmed = cleaned.strip(" .!?")
        bare = re.fullmatch(r"(?:around|about|maybe|approx|approximately|rs\.?|pkr)?\s*(\d+(?:\.\d+)?)\s*", trimmed)
        if bare:
            return int(float(bare.group(1)))

        word_only = parse_number_phrase(trimmed)
        if word_only is not None:
            return word_only

        # Qualitative budget preferences (from intent_data.csv)
        party_size = travellers or 2
        if any(w in cleaned for w in ["cheap", "low budget", "budget friendly", "economical", "limited", "not spend too much", "don't want to spend"]):
            return max(30000, party_size * 18000)
        if any(w in cleaned for w in ["moderate", "standard", "average", "medium", "normal"]):
            return max(60000, party_size * 28000)
        if any(w in cleaned for w in ["luxury", "open budget", "no limit", "unlimited", "anything"]):
            return max(150000, party_size * 50000)

    return None


def extract_travellers(text, expected=None):
    cleaned = text.lower().strip()

    if re.search(r"\b(alone|myself|solo|just me|only me)\b", cleaned):
        return 1

    if re.search(r"\b(couple|two of us|both of us|me and my (?:wife|husband|partner|friend|brother|sister))\b", cleaned):
        return 2

    me_plus = re.search(r"\bme\s*(?:and|\+|plus|with)\s*(\d+)\b", cleaned)
    if me_plus:
        total = 1 + int(me_plus.group(1))
        if 1 <= total <= 50:
            return total

    patterns = [
        r"\b(?:group|party|family)\s+of\s+(\d+)\b",
        r"\b(\d+)\s*(?:people|person|persons|traveller|travellers|traveler|travelers|members|friends|adults|kids|guys|girls|of us)\b",
        r"\b(?:we are|there are|we're|we will be|total|travelling with|traveling with)\s+(\d+)\b",
    ]

    for pattern in patterns:
        match = re.search(pattern, cleaned)
        if match:
            number = int(match.group(1))
            if 1 <= number <= 50:
                return number

    # Word-based traveller counts like "four people", "family of four"
    for word, number in ONES_WORDS.items():
        if 1 <= number <= 19:
            word_patterns = [
                rf"\b{word}\s+(?:people|person|persons|travellers|travelers|friends|members|adults|guys|of us)\b",
                rf"\b(?:group|party|family)\s+of\s+{word}\b",
                rf"\b(?:we are|there are)\s+{word}\b",
            ]
            if any(re.search(p, cleaned) for p in word_patterns):
                return number

    if expected == "travellers":
        trimmed = cleaned.strip(" .!?")
        bare = re.fullmatch(r"(?:around|about|maybe|approx|just|only)?\s*(\d+)\s*", trimmed)
        if bare:
            return int(bare.group(1))

        word_num = parse_number_phrase(re.sub(r"^(?:around|about|maybe|approx|just|only)\s+", "", trimmed))
        if word_num is not None and 1 <= word_num <= 50:
            return word_num

    return None


def extract_duration(text, expected=None):
    cleaned = text.lower().strip()

    if "long weekend" in cleaned:
        return 3
    if "weekend" in cleaned:
        return 2
    if re.search(r"\b(a couple of days|few days|short trip|quick getaway)\b", cleaned):
        return 3

    week_digit = re.search(r"\b(\d+)\s*weeks?\b", cleaned)
    if week_digit:
        return int(week_digit.group(1)) * 7

    if re.search(r"\b(one week|a week|full week|week long)\b", cleaned):
        return 7
    if re.search(r"\b(two weeks)\b", cleaned):
        return 14

    # Prefer explicit days over nights when both appear ("4 days 3 nights")
    day_match = re.search(r"\b(\d+)\s*[-]?\s*days?\b", cleaned)
    if day_match:
        return int(day_match.group(1))

    night_match = re.search(r"\b(\d+)\s*[-]?\s*nights?\b", cleaned)
    if night_match:
        return int(night_match.group(1))

    for word, number in ONES_WORDS.items():
        if 1 <= number <= 19 and re.search(rf"\b{word}\s+(?:days?|nights?)\b", cleaned):
            return number

    if expected == "duration":
        trimmed = cleaned.strip(" .!?")
        bare = re.fullmatch(r"(?:around|about|maybe|approx|for|just)?\s*(\d+)\s*", trimmed)
        if bare:
            return int(bare.group(1))

        word_num = parse_number_phrase(re.sub(r"^(?:around|about|maybe|approx|for|just)\s+", "", trimmed))
        if word_num is not None and 1 <= word_num <= 60:
            return word_num

    return None


def extract_starting_city(text):
    text_lower = text.lower()
    for canonical, aliases in CITY_ALIASES.items():
        for alias in aliases:
            if re.search(r"\b" + re.escape(alias) + r"\b", text_lower):
                return canonical
    return None


def extract_interests(text, expected=None):
    text_lower = text.lower()
    found = []

    for interest, aliases in INTEREST_ALIASES.items():
        for alias in aliases:
            if re.search(r"\b" + re.escape(alias) + r"\b", text_lower):
                found.append(interest)
                break

    if not found and expected == "interests":
        if any(w in text_lower for w in ["all", "everything", "anything", "surprise", "any"]):
            found = ["nature", "sightseeing", "hiking", "adventure"]

    return found


def estimate_trip_cost(destination, days, travellers, accommodation="standard"):
    """Predict trip cost breakdown using the trained ML estimator (or formula fallback)."""
    dest_lower = (destination or "Hunza").lower()
    days = max(1, min(int(days or 3), 10))
    travellers = max(1, min(int(travellers or 2), 8))
    tier = accommodation if accommodation in ("budget", "standard", "luxury") else "standard"

    if budget_estimator_bundle is not None:
        feature_cols = budget_estimator_bundle["feature_cols"]
        row = {col: 0 for col in feature_cols}
        row[f"destination_{dest_lower}"] = 1
        row["trip_days"] = days
        row["travellers"] = travellers
        row[f"accommodation_{tier}"] = 1
        X_df = pd.DataFrame([row], columns=feature_cols)
        preds = budget_estimator_bundle["model"].predict(X_df)[0]
        transport, hotel, food, other = [max(0, int(round(val))) for val in preds]
        if days == 1:
            hotel = 0
        total = transport + hotel + food + other
        return {
            "destination": dest_lower.title(),
            "days": days,
            "travellers": travellers,
            "accommodation": tier,
            "transport_pkr": transport,
            "accommodation_pkr": hotel,
            "food_pkr": food,
            "other_pkr": other,
            "estimated_total_pkr": total,
        }

    # Fallback if estimator file is missing
    base = {"hunza": 12000, "skardu": 15000, "naran": 8000, "murree": 5000, "swat": 7000}
    transport = travellers * base.get(dest_lower, 10000)
    hotel = math.ceil(travellers / 2) * max(days - 1, 0) * (3000 if tier == "budget" else 6000 if tier == "standard" else 11000)
    food = travellers * days * 1700
    other = travellers * days * 900
    return {
        "destination": dest_lower.title(),
        "days": days,
        "travellers": travellers,
        "accommodation": tier,
        "transport_pkr": transport,
        "accommodation_pkr": hotel,
        "food_pkr": food,
        "other_pkr": other,
        "estimated_total_pkr": transport + hotel + food + other,
    }


def build_itinerary(destination, days):
    dest = destination or "Hunza"
    templates = SAMPLE_ITINERARIES.get(dest, SAMPLE_ITINERARIES["Hunza"])
    num_days = max(1, min(int(days or len(templates)), 10))
    plan = []
    for i in range(num_days):
        activity = templates[i] if i < len(templates) else (
            f"Free exploration day in {dest}: scenic viewpoints, local cuisine & relaxation."
        )
        plan.append({"day": i + 1, "title": f"Day {i + 1}", "plan": activity})
    return {"destination": dest, "days": num_days, "schedule": plan}


def get_recommendations(memory):
    """Return exact matches first; if none match strictly, return closest alternatives with explanations."""
    exact_results = []
    closest_candidates = []

    dest = (memory.get("destination") or "").lower()
    budget = memory.get("budget") or 0
    travellers = memory.get("travellers") or 1
    duration = memory.get("duration") or 1
    user_interests = set(memory.get("interests") or [])

    for _, package in packages.iterrows():
        pkg_dest = str(package["destination"])
        pkg_days = int(package["days"])
        pkg_price_pp = int(package["price_per_person"])
        total_price = pkg_price_pp * travellers
        pkg_interests = set(str(package["interests"]).lower().replace(",", " ").split())
        matched_interests = sorted(user_interests & pkg_interests)

        dest_match = pkg_dest.lower() == dest
        budget_match = total_price <= budget
        duration_match = pkg_days <= duration

        if dest_match and budget_match and duration_match and matched_interests:
            exact_results.append({
                "destination": pkg_dest,
                "days": pkg_days,
                "price_per_person": pkg_price_pp,
                "total_price": total_price,
                "matched_interests": matched_interests,
                "all_interests": sorted(pkg_interests),
                "match_type": "exact",
                "note": "Matches all your preferences!",
            })
        else:
            # Score how close this package is so users never hit an unexplained dead end
            score = 0
            reasons = []
            if dest_match:
                score += 4
            else:
                reasons.append(f"Alternative destination: {pkg_dest}")
            if budget_match:
                score += 3
            else:
                diff = total_price - budget
                reasons.append(f"{diff:,} PKR above budget")
            if duration_match:
                score += 2
            else:
                reasons.append(f"Requires {pkg_days} days (you chose {duration})")
            if matched_interests:
                score += 2 + len(matched_interests)
            else:
                reasons.append(f"Activities: {', '.join(sorted(pkg_interests))}")

            if dest_match or (budget_match and duration_match):
                closest_candidates.append((
                    -score,
                    total_price,
                    {
                        "destination": pkg_dest,
                        "days": pkg_days,
                        "price_per_person": pkg_price_pp,
                        "total_price": total_price,
                        "matched_interests": matched_interests or sorted(pkg_interests),
                        "all_interests": sorted(pkg_interests),
                        "match_type": "closest",
                        "note": " · ".join(reasons),
                    },
                ))

    if exact_results:
        exact_results.sort(key=lambda r: (-len(r["matched_interests"]), r["total_price"]))
        return exact_results, "exact"

    closest_candidates.sort(key=lambda item: (item[0], item[1]))
    closest = [item[2] for item in closest_candidates[:3]]
    return closest, "closest"


def get_next_question(memory):
    if not memory["destination"]:
        return "destination"
    if not memory["budget"]:
        return "budget"
    if not memory["travellers"]:
        return "travellers"
    if not memory["duration"]:
        return "duration"
    if not memory["interests"]:
        return "interests"
    return None


def get_progress(memory):
    core_fields = ["destination", "budget", "travellers", "duration", "interests"]
    completed = sum(1 for field in core_fields if memory.get(field))
    return {
        "completed": completed,
        "total": len(core_fields),
        "percent": int((completed / len(core_fields)) * 100),
        "missing": [f for f in core_fields if not memory.get(f)],
    }


def question_response(field, memory=None, retry_count=0):
    travellers = (memory or {}).get("travellers") or 2

    if field == "destination":
        if retry_count > 0:
            prompt = (
                "I didn't quite catch a destination name. "
                "Just tap one of the scenic Pakistani spots below (or tap **Surprise Me** and I'll pick a favorite!):"
            )
            options = [
                {"label": "🏔️ Hunza", "value": "Hunza"},
                {"label": "💎 Skardu", "value": "Skardu"},
                {"label": "🌊 Naran", "value": "Naran"},
                {"label": "🌲 Swat", "value": "Swat"},
                {"label": "⛰️ Murree", "value": "Murree"},
                {"label": "✨ Surprise Me", "value": "Hunza"},
            ]
        else:
            prompt = "Which destination would you like to visit? Tap a spot below or type any place in northern Pakistan:"
            options = [
                {"label": "🏔️ Hunza", "value": "Hunza"},
                {"label": "💎 Skardu", "value": "Skardu"},
                {"label": "🌊 Naran", "value": "Naran"},
                {"label": "🌲 Swat", "value": "Swat"},
                {"label": "⛰️ Murree", "value": "Murree"},
                {"label": "🤔 Help me choose", "value": "Suggest a destination"},
            ]
        return prompt, options

    if field == "budget":
        if retry_count > 0:
            prompt = (
                "No worries! You can type any amount like **50k** or **60000**, "
                "tap a preset below, or ask me to estimate it for you:"
            )
        else:
            prompt = (
                "What is your total travel budget in PKR? "
                "Type an amount (like `50000`, `50k`, or `1 lakh`) or tap a quick preset:"
            )
        options = [
            {"label": "💸 30,000 PKR", "value": "30000 PKR"},
            {"label": "💰 50,000 PKR", "value": "50000 PKR"},
            {"label": "💵 80,000 PKR", "value": "80000 PKR"},
            {"label": "💎 120,000 PKR", "value": "120000 PKR"},
            {"label": "🧮 Estimate my budget", "value": "Estimate my trip budget"},
        ]
        return prompt, options

    if field == "travellers":
        if retry_count > 0:
            prompt = (
                "How many people will be travelling in total? "
                "You can just type a number like `2` or `4`, or tap one of these:"
            )
        else:
            prompt = "How many people are travelling? Tap an option or type a number:"
        options = [
            {"label": "🧍 Solo (1)", "value": "1 person"},
            {"label": "👫 Couple (2)", "value": "2 people"},
            {"label": "👨‍👩‍👧 3 People", "value": "3 people"},
            {"label": "👨‍👩‍👧‍👦 4 People", "value": "4 people"},
            {"label": "🚐 Group (5+)", "value": "5 people"},
        ]
        return prompt, options

    if field == "duration":
        if retry_count > 0:
            prompt = (
                "How many days would you like your trip to be? "
                "Just tap a quick option or type a number like `4`:"
            )
        else:
            prompt = "How many days do you want to travel?"
        options = [
            {"label": "⚡ 2 Days (Weekend)", "value": "2 days"},
            {"label": "🌿 3 Days", "value": "3 days"},
            {"label": "🏔️ 4 Days", "value": "4 days"},
            {"label": "🎒 5 Days", "value": "5 days"},
            {"label": "📅 7 Days (1 Week)", "value": "7 days"},
        ]
        return prompt, options

    if field == "interests":
        if retry_count > 0:
            prompt = (
                "Pick at least one activity you enjoy (or tap **Surprise me / All** to include everything!):"
            )
            options = [
                {"label": "🥾 Hiking", "value": "I enjoy hiking"},
                {"label": "🧗 Adventure", "value": "I enjoy adventure"},
                {"label": "⛺ Camping", "value": "I enjoy camping"},
                {"label": "🌿 Nature", "value": "I enjoy nature"},
                {"label": "📸 Sightseeing", "value": "I enjoy sightseeing"},
                {"label": "✨ All of them", "value": "I enjoy everything"},
            ]
        else:
            prompt = "What activities do you enjoy? Tap one or type a few (like `hiking and lakes`):"
            options = [
                {"label": "🥾 Hiking", "value": "I enjoy hiking"},
                {"label": "🧗 Adventure", "value": "I enjoy adventure"},
                {"label": "⛺ Camping", "value": "I enjoy camping"},
                {"label": "🌿 Nature", "value": "I enjoy nature"},
                {"label": "📸 Sightseeing", "value": "I enjoy sightseeing"},
            ]
        return prompt, options

    return None, []


def format_acknowledgments(updates):
    if not updates:
        return ""
    parts = []
    if "destination" in updates:
        parts.append(f"Destination: **{updates['destination']}**")
    if "budget" in updates:
        parts.append(f"Budget: **{updates['budget']:,} PKR**")
    if "travellers" in updates:
        n = updates["travellers"]
        parts.append(f"Travellers: **{n} {'person' if n == 1 else 'people'}**")
    if "duration" in updates:
        d = updates["duration"]
        parts.append(f"Duration: **{d} {'day' if d == 1 else 'days'}**")
    if "interests" in updates:
        parts.append(f"Interests: **{', '.join(i.title() for i in updates['interests'])}**")
    if "starting_city" in updates:
        parts.append(f"Departing from: **{updates['starting_city']}**")
    return "Got it! " + " · ".join(parts) + ".\n\n"


def predict_intent_with_confidence(message):
    try:
        if hasattr(intent_model, "predict_proba"):
            probs = intent_model.predict_proba([message])[0]
            idx = int(probs.argmax())
            return str(intent_model.classes_[idx]), float(probs[idx])
        return str(intent_model.predict([message])[0]), 1.0
    except Exception:
        return "unknown", 0.0


@app.route("/", methods=["GET"])
def home():
    if request.accept_mimetypes.accept_html and not request.accept_mimetypes.best == "application/json":
        return render_template("index.html")
    return "Safarivo Python AI is running!"


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "intent_model_loaded": intent_model is not None,
        "budget_estimator_loaded": budget_estimator_bundle is not None,
        "packages_count": int(len(packages)),
    })


@app.route("/packages", methods=["GET"])
def list_packages():
    return jsonify({"packages": packages.to_dict(orient="records")})


@app.route("/estimate-budget", methods=["POST"])
def api_estimate_budget():
    data = request.get_json(silent=True) or {}
    destination = data.get("destination") or "Hunza"
    days = data.get("days") or 3
    travellers = data.get("travellers") or 2
    accommodation = data.get("accommodation") or "standard"
    estimate = estimate_trip_cost(destination, days, travellers, accommodation)
    tiers = {
        tier: estimate_trip_cost(destination, days, travellers, tier)
        for tier in ("budget", "standard", "luxury")
    }
    return jsonify({"estimate": estimate, "tiers": tiers})


@app.route("/itinerary", methods=["POST"])
def api_itinerary():
    data = request.get_json(silent=True) or {}
    destination = data.get("destination") or "Hunza"
    days = data.get("days") or 4
    return jsonify({"itinerary": build_itinerary(destination, days)})


@app.route("/update-memory", methods=["POST"])
def update_memory():
    data = request.get_json(silent=True) or {}
    session_id = str(data.get("session_id", "default"))
    memory = get_memory(session_id)

    field = data.get("field")
    value = data.get("value")
    allowed = {"destination", "budget", "travellers", "duration", "starting_city", "interests"}
    if field not in allowed:
        return jsonify({"message": "Invalid field."}), 400

    if value is None or value == "" or value == []:
        memory[field] = [] if field == "interests" else None
    elif field == "budget":
        memory["budget"] = max(1000, int(value))
    elif field == "travellers":
        memory["travellers"] = max(1, min(50, int(value)))
    elif field == "duration":
        memory["duration"] = max(1, min(60, int(value)))
    elif field == "interests":
        memory["interests"] = list(value) if isinstance(value, list) else [str(value)]
    else:
        memory[field] = str(value)

    memory["retries"] = {}
    next_field = get_next_question(memory)
    if next_field:
        reply, options = question_response(next_field, memory)
        recommendations = []
    else:
        recommendations, match_mode = get_recommendations(memory)
        reply = (
            "Updated! Here are the matching tour packages:"
            if match_mode == "exact"
            else "Updated! Here are the closest tour packages for your trip:"
        )
        options = [
            {"label": "📋 Build Day-by-Day Itinerary", "value": "Make a travel itinerary"},
            {"label": "🧮 Estimate Custom Budget", "value": "Estimate my trip budget"},
            {"label": "🔄 Start New Trip", "value": "Start over"},
        ]

    return jsonify({
        "message": reply,
        "session_id": session_id,
        "memory": memory,
        "progress": get_progress(memory),
        "options": options,
        "recommendations": recommendations,
    })


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    message = str(data.get("message", "")).strip()

    if not message:
        return jsonify({"message": "Please enter a message."}), 400

    session_id = str(data.get("session_id", "default"))
    memory = get_memory(session_id)
    text = message.lower()

    # Predict intent with ML model
    intent, confidence = predict_intent_with_confidence(message)

    # Which field is currently expected?
    expected = get_next_question(memory)

    # Extract all entities in the message
    updates = {}
    validation_issue = None

    destination = extract_destination(message)
    if destination:
        memory["destination"] = destination
        updates["destination"] = destination

    budget = extract_budget(message, expected, memory.get("travellers"))
    if budget is not None:
        if budget < 1000 and expected == "budget":
            if 10 <= budget <= 500:
                validation_issue = (
                    f"Did you mean **{budget * 1000:,} PKR** ({budget}k)? "
                    f"{budget:,} PKR is too low for a tour package (trips start from ~12,000 PKR/person)."
                )
            else:
                validation_issue = (
                    f"{budget:,} PKR is below minimum tour costs (starting around 12,000 PKR/person). "
                    "Please enter a realistic total budget or tap a preset below!"
                )
        elif budget > 0:
            memory["budget"] = budget
            updates["budget"] = budget

    travellers = extract_travellers(message, expected)
    if travellers is not None:
        if 1 <= travellers <= 50:
            memory["travellers"] = travellers
            updates["travellers"] = travellers
        else:
            validation_issue = "Please enter between **1 and 50** travellers (e.g., `2 people` or `solo`)."

    duration = extract_duration(message, expected)
    if duration is not None:
        if 1 <= duration <= 60:
            memory["duration"] = duration
            updates["duration"] = duration
        else:
            validation_issue = "Please choose a trip length between **1 and 60 days**."

    starting_city = extract_starting_city(message)
    if starting_city:
        memory["starting_city"] = starting_city
        updates["starting_city"] = starting_city

    interests = extract_interests(message, expected)
    if interests:
        added_interests = []
        for interest in interests:
            if interest not in memory["interests"]:
                memory["interests"].append(interest)
                added_interests.append(interest)
        updates["interests"] = added_interests or interests

    # Override ML intent when concrete entities were extracted,
    # unless the user clearly asked for an action (cost estimate, itinerary, help, reset).
    action_intents = {"budget_estimate_request", "itinerary_request", "help_request", "reset_request"}
    if not (intent in action_intents and confidence >= 0.45):
        if destination:
            intent = "destination_request"
        elif budget is not None and not validation_issue:
            intent = "budget_provided"
        elif travellers is not None and not validation_issue:
            intent = "travellers_provided"
        elif duration is not None and not validation_issue:
            intent = "duration_provided"
        elif interests:
            intent = "interest_provided"
        elif starting_city:
            intent = "starting_city_provided"

    # Reset retry counter for any field we successfully captured
    for key in updates:
        memory["retries"].pop(key, None)

    options = []
    recommendations = []
    budget_estimate = None
    itinerary = None

    # 1. Handle explicit reset request
    if intent == "reset_request" and not updates:
        sessions.pop(session_id, None)
        fresh = get_memory(session_id)
        reply = (
            "Fresh start! 🔄 I've cleared your previous trip details.\n\n"
            "Where would you like to go next?"
        )
        _, options = question_response("destination", fresh)
        return jsonify({
            "message": reply,
            "intent": intent,
            "confidence": round(confidence, 3),
            "session_id": session_id,
            "memory": fresh,
            "progress": get_progress(fresh),
            "options": options,
            "recommendations": [],
        })

    # 2. Handle help / beginner onboarding request
    if intent == "help_request" and not updates:
        next_field = get_next_question(memory)
        _, current_options = question_response(next_field, memory) if next_field else (None, [])
        reply = (
            "Here's how **Safarivo AI** works — it's super easy! 😊\n\n"
            "• **Just tap the quick buttons** below any message — no typing needed!\n"
            "• **Or type naturally**, even all at once: *\"4-day Hunza trip for 3 people under 80k, I like hiking\"*\n"
            "• **Ask anytime** for a *cost estimate*, *day-by-day itinerary*, or say *\"start over\"*.\n\n"
            + (f"Right now we're on **{next_field.replace('_', ' ')}** — tap a choice below:" if next_field else "Your trip plan is already complete! Choose what you'd like to do next:")
        )
        if not next_field:
            current_options = [
                {"label": "📋 Show Day-by-Day Itinerary", "value": "Make a travel itinerary"},
                {"label": "🧮 Estimate Custom Budget", "value": "Estimate my trip budget"},
                {"label": "🔄 Start New Trip", "value": "Start over"},
            ]
        return jsonify({
            "message": reply,
            "intent": intent,
            "confidence": round(confidence, 3),
            "session_id": session_id,
            "memory": memory,
            "progress": get_progress(memory),
            "options": current_options,
            "recommendations": [],
        })

    # 3. Handle greeting (both pure regex and ML greeting intent)
    if (
        re.fullmatch(
            r"(hi|hello|hey|salam|assalam\s*o?\s*alaikum|assalamualaikum|aoa|good morning|good afternoon|good evening|hi there|hello there|hey safarivo)[!. ]*",
            text,
        )
        or (intent == "greeting" and not updates)
    ):
        next_field = get_next_question(memory)
        progress = get_progress(memory)
        if progress["completed"] == 0:
            reply = (
                "Assalam-o-Alaikum & welcome to **Safarivo**! ✨\n"
                "I'll help you find the perfect Pakistan tour package, estimate your budget, and build a daily itinerary.\n\n"
                "To get started, **which destination** sounds exciting to you?"
            )
            _, options = question_response("destination", memory)
        else:
            q_text, options = question_response(next_field, memory) if next_field else (
                "Your trip details are ready! Would you like to view your itinerary or start a new search?",
                [
                    {"label": "📋 View Itinerary", "value": "Make a travel itinerary"},
                    {"label": "🔄 Start New Trip", "value": "Start over"},
                ],
            )
            reply = f"Hello again! 👋 We already saved {progress['completed']}/5 trip details. {q_text}"

        return jsonify({
            "message": reply,
            "intent": "greeting",
            "confidence": round(confidence, 3),
            "session_id": session_id,
            "memory": memory,
            "progress": progress,
            "options": options,
            "recommendations": [],
        })

    # 4. Handle gratitude without ignoring context
    if intent == "gratitude" and not updates:
        next_field = get_next_question(memory)
        if next_field:
            q_text, options = question_response(next_field, memory)
            reply = f"You're very welcome! 😊 Whenever you're ready — {q_text}"
        else:
            reply = "You're very welcome! 😊 Would you like a day-by-day itinerary, a detailed cost breakdown, or to plan another trip?"
            options = [
                {"label": "📋 Build Day-by-Day Itinerary", "value": "Make a travel itinerary"},
                {"label": "🧮 Detailed Cost Breakdown", "value": "Estimate my trip budget"},
                {"label": "🔄 Plan Another Trip", "value": "Start over"},
            ]
        return jsonify({
            "message": reply,
            "intent": intent,
            "confidence": round(confidence, 3),
            "session_id": session_id,
            "memory": memory,
            "progress": get_progress(memory),
            "options": options,
            "recommendations": [],
        })

    # 5. Handle budget estimation request using trained ML regressor
    if intent == "budget_estimate_request":
        dest = memory.get("destination") or "Hunza"
        days = memory.get("duration") or 3
        trav = memory.get("travellers") or 2
        budget_est = estimate_trip_cost(dest, days, trav, "standard")
        budget_tier = estimate_trip_cost(dest, days, trav, "budget")
        luxury_tier = estimate_trip_cost(dest, days, trav, "luxury")
        budget_estimate = {
            "budget": budget_tier,
            "standard": budget_est,
            "luxury": luxury_tier,
        }
        reply = (
            f"{format_acknowledgments(updates)}"
            f"Here's an AI cost estimate for **{dest}** ({days} days, {trav} {'person' if trav == 1 else 'people'}):\n\n"
            f"• **Budget stay:** ~**{budget_tier['estimated_total_pkr']:,} PKR**\n"
            f"• **Standard stay:** ~**{budget_est['estimated_total_pkr']:,} PKR** "
            f"(Transport {budget_est['transport_pkr']:,} + Hotel {budget_est['accommodation_pkr']:,} + Food {budget_est['food_pkr']:,} + Other {budget_est['other_pkr']:,})\n"
            f"• **Luxury stay:** ~**{luxury_tier['estimated_total_pkr']:,} PKR**\n\n"
            "Tap a tier below to set it as your budget, or tell me your own amount!"
        )
        options = [
            {"label": f"💸 Use Budget ({budget_tier['estimated_total_pkr']:,})", "value": f"My budget is {budget_tier['estimated_total_pkr']} PKR"},
            {"label": f"💰 Use Standard ({budget_est['estimated_total_pkr']:,})", "value": f"My budget is {budget_est['estimated_total_pkr']} PKR"},
            {"label": f"💎 Use Luxury ({luxury_tier['estimated_total_pkr']:,})", "value": f"My budget is {luxury_tier['estimated_total_pkr']} PKR"},
        ]
        return jsonify({
            "message": reply,
            "intent": intent,
            "confidence": round(confidence, 3),
            "session_id": session_id,
            "memory": memory,
            "progress": get_progress(memory),
            "options": options,
            "recommendations": [],
            "budget_estimate": budget_estimate,
        })

    # 6. Handle itinerary request
    if intent == "itinerary_request":
        dest = memory.get("destination")
        if not dest:
            reply = "I'd love to build a day-by-day itinerary! First, which destination are you thinking of?"
            _, options = question_response("destination", memory)
        else:
            days = memory.get("duration") or 4
            itinerary = build_itinerary(dest, days)
            lines = [f"**{item['title']}:** {item['plan']}" for item in itinerary["schedule"]]
            next_field = get_next_question(memory)
            if next_field:
                q_text, options = question_response(next_field, memory)
                tail = f"\n\nTo also match tour packages, {q_text}"
            else:
                tail = "\n\nWould you like to adjust anything or start a new trip?"
                options = [
                    {"label": "🧮 Cost Breakdown", "value": "Estimate my trip budget"},
                    {"label": "🔄 Plan Another Trip", "value": "Start over"},
                ]
            reply = (
                f"{format_acknowledgments(updates)}"
                f"Here is your **{itinerary['days']}-day {dest} itinerary**:\n\n"
                + "\n".join(lines)
                + tail
            )
        return jsonify({
            "message": reply,
            "intent": intent,
            "confidence": round(confidence, 3),
            "session_id": session_id,
            "memory": memory,
            "progress": get_progress(memory),
            "options": options,
            "recommendations": [],
            "itinerary": itinerary,
        })

    # 7. Handle destination suggestion request ("Suggest a destination", "I don't know where to go")
    if intent == "destination_request" and not destination and not memory.get("destination"):
        highlights = "\n".join(f"• **{name}:** {desc}" for name, desc in DESTINATION_HIGHLIGHTS.items())
        reply = (
            "Here are Pakistan's top 5 destinations — pick whichever matches your vibe:\n\n"
            f"{highlights}"
        )
        options = [
            {"label": "🏔️ Hunza", "value": "Hunza"},
            {"label": "💎 Skardu", "value": "Skardu"},
            {"label": "🌊 Naran", "value": "Naran"},
            {"label": "🌲 Swat", "value": "Swat"},
            {"label": "⛰️ Murree", "value": "Murree"},
        ]
        return jsonify({
            "message": reply,
            "intent": intent,
            "confidence": round(confidence, 3),
            "session_id": session_id,
            "memory": memory,
            "progress": get_progress(memory),
            "options": options,
            "recommendations": [],
        })

    # 8. Validation feedback when user typed an out-of-range value (e.g. budget=50)
    if validation_issue:
        next_field = get_next_question(memory)
        _, options = question_response(next_field, memory, retry_count=1)
        if next_field == "budget" and budget and 10 <= budget <= 500:
            options.insert(0, {"label": f"✅ Yes, {budget * 1000:,} PKR", "value": f"{budget * 1000} PKR"})
        return jsonify({
            "message": validation_issue,
            "intent": intent,
            "confidence": round(confidence, 3),
            "session_id": session_id,
            "memory": memory,
            "progress": get_progress(memory),
            "options": options,
            "recommendations": [],
        })

    # 9. Normal slot-filling or final recommendation flow
    next_field = get_next_question(memory)
    ack = format_acknowledgments(updates)

    if next_field:
        # Check if user's answer didn't fill ANY field and didn't match the expected field
        if not updates:
            retries = memory["retries"].get(next_field, 0) + 1
            memory["retries"][next_field] = retries
            q_text, options = question_response(next_field, memory, retry_count=retries)
            reply = f"I want to make sure I get that right! {q_text}"
        else:
            memory["retries"].pop(next_field, None)
            q_text, options = question_response(next_field, memory, retry_count=0)
            reply = f"{ack}{q_text}"
    else:
        recommendations, match_mode = get_recommendations(memory)
        budget_estimate = estimate_trip_cost(
            memory["destination"], memory["duration"], memory["travellers"], "standard"
        )
        if match_mode == "exact":
            reply = (
                f"{ack}Awesome — I found **{len(recommendations)}** tour "
                f"{'package' if len(recommendations) == 1 else 'packages'} matching all your preferences! 🎉"
            )
            options = [
                {"label": "📋 Build Day-by-Day Itinerary", "value": "Make a travel itinerary"},
                {"label": "🧮 Full Cost Breakdown", "value": "Estimate my trip budget"},
                {"label": "🔄 Plan Another Trip", "value": "Start over"},
            ]
        else:
            reply = (
                f"{ack}No single package matched all 5 filters strictly, so I found the **closest options** for you "
                f"(and an AI custom trip estimate of ~**{budget_estimate['estimated_total_pkr']:,} PKR**):"
            )
            suggested_budget = max(
                [r["total_price"] for r in recommendations if r["destination"].lower() == memory["destination"].lower()]
                or [budget_estimate["estimated_total_pkr"]]
            )
            options = [
                {"label": f"💰 Adjust budget to {suggested_budget:,} PKR", "value": f"My budget is {suggested_budget} PKR"},
                {"label": "📅 Allow 5 days", "value": "5 days"},
                {"label": "📋 Build Itinerary Anyway", "value": "Make a travel itinerary"},
                {"label": "🔄 Start Over", "value": "Start over"},
            ]

    return jsonify({
        "message": reply,
        "intent": intent,
        "confidence": round(confidence, 3),
        "session_id": session_id,
        "memory": memory,
        "progress": get_progress(memory),
        "options": options,
        "recommendations": recommendations,
        "budget_estimate": budget_estimate,
    })


@app.route("/reset", methods=["POST"])
def reset():
    data = request.get_json(silent=True) or {}
    session_id = str(data.get("session_id", "default"))
    sessions.pop(session_id, None)
    fresh = get_memory(session_id)
    _, options = question_response("destination", fresh)

    return jsonify({
        "message": "Conversation reset successfully. Ready to plan a new trip!",
        "session_id": session_id,
        "memory": fresh,
        "progress": get_progress(fresh),
        "options": options,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
