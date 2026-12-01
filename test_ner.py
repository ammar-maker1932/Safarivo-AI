
import spacy

nlp = spacy.load("assets/ner_model")

tests = [
    "I want a 5 day trip to Hunza for 4 people with 80k budget and hiking from Lahore.",
    "Plan 3 days in Skardu for two travellers, budget 50k, we love camping from Islamabad.",
    "We are a group of 4 visiting Naran for a week. We like nature. Budget is 100k, leaving Karachi.",
    "Murree trip, 2 friends, 20k, sightseeing, 2 days, starting from Rawalpindi."
]

for text in tests:
    doc = nlp(text)

    print("\nInput:", text)
    print("Detected:")

    for ent in doc.ents:
        print(f"{ent.text} -> {ent.label_}")
