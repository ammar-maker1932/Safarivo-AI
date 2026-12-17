
from flask import Flask, request, jsonify
import pandas as pd
import pickle
import re

app = Flask(__name__)

with open("assets/intent_model.pkl", "rb") as file:
    intent_model = pickle.load(file)

packages = pd.read_csv("dataset/tour_packages.csv")

memory = {
    "destination": None,
    
    "budget": None,
    "travellers": None,
    "interests": []
}

destinations = ["hunza", "skardu", "naran", "murree", "swat"]

interest_aliases = {
    "hiking": ["hiking", "hike", "trekking", "trek"],
    "adventure": ["adventure", "adventurous"],
    "camping": ["camping", "camp"],
    "nature": ["nature", "natural places"],
    "sightseeing": ["sightseeing", "sight seeing", "exploring"]
}

number_words = {
    "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10
}

def extract_budget(text):
    text = text.lower().replace(",", "")

    match = re.search(
        r'(?:budget|rs|pkr|rupees)\s*(?:is|of|:)?\s*(\d+(?:\.\d+)?\s*k?)'
        r'|(\d+(?:\.\d+)?\s*k?)\s*(?:rs|pkr|rupees)',
        text
    )

    if match:
        value = match.group(1) or match.group(2)
        value = value.strip().lower()

        if value.endswith("k"):
            return int(float(value[:-1]) * 1000)

        return int(float(value))

    match = re.search(
        r'(?:budget|afford|spend|cost)\D{0,20}(\d+(?:\.\d+)?\s*k?)',
        text
    )

    if match:
        value = match.group(1).strip().lower()

        if value.endswith("k"):
            return int(float(value[:-1]) * 1000)

        return int(float(value))

    return None


def extract_travellers(text):
    text = text.lower()

    patterns = [
        r'(?:group|party)\s+of\s+(\d+)',
        r'(\d+)\s+(?:people|persons|travellers|travelers|members|friends)',
        r'(?:we are|there are|traveling with|travelling with|for)\s+(\d+)',
        r'(\d+)\s+(?:of us)\b'
    ]

    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return int(match.group(1))

    for word, number in number_words.items():
        if re.search(
            r'\b' + word + r'\s+(?:people|persons|travellers|travelers|members|friends)',
            text
        ):
            return number

        if re.search(r'\bgroup of\s+' + word + r'\b', text):
            return number

    return None


def extract_interests(text):
    text = text.lower()
    found = []

    for interest, aliases in interest_aliases.items():
        for alias in aliases:
            if alias in text:
                found.append(interest)
                break

    return found


@app.route("/", methods=["GET"])
def home():
    return "Safarivo Python AI is running!"


@app.route("/chat", methods=["POST"])
def chat():
    global memory

    data = request.get_json() or {}
    message = data.get("message", "").strip()
    text = message.lower()

    intent = intent_model.predict([message])[0]

    # Destination extraction
    for place in destinations:
        if place in text:
            memory["destination"] = place.title()

    # Budget extraction
    budget = extract_budget(text)
    if budget is not None:
        memory["budget"] = budget

    # Travellers extraction
    travellers = extract_travellers(text)
    if travellers is not None:
        memory["travellers"] = travellers

    # Interest extraction
    found_interests = extract_interests(text)
    for interest in found_interests:
        if interest not in memory["interests"]:
            memory["interests"].append(interest)

    # Conversation
    if not memory["destination"]:
        reply = "Which destination would you like to visit?"

    elif not memory["budget"]:
        reply = "What is your total travel budget in PKR?"

    elif not memory["travellers"]:
        reply = "How many people are travelling?"

    elif not memory["interests"]:
        reply = "What activities do you enjoy, such as hiking, nature or camping?"

    else:
        results = []

        for _, package in packages.iterrows():
            total = int(package["price_per_person"] * memory["travellers"])

            package_interests = package["interests"].lower().split()

            matched = set(memory["interests"]).intersection(package_interests)

            destination_match = (
                package["destination"].lower() == memory["destination"].lower()
            )

            if total <= memory["budget"] and matched and destination_match:
                results.append(
                    f'{package["destination"]} | {int(package["days"])} days | '
                    f'{total:,} PKR total'
                )

        if results:
            reply = (
                "Here are the packages matching your preferences:\n\n"
                + "\n".join(results)
            )
        else:
            reply = (
                "No matching packages were found within your budget. "
                "You can try a different budget or destination."
            )

    return jsonify({
        "message": reply,
        "intent": intent,
        "memory": memory
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
