
import spacy
from spacy.training.example import Example
import random

nlp = spacy.blank("en")
ner = nlp.add_pipe("ner")

labels = [
    "DESTINATION",
    "BUDGET",
    "TRAVELLERS",
    "DURATION",
    "INTEREST",
    "STARTING_CITY"
]

for label in labels:
    ner.add_label(label)

destinations = ["Hunza", "Skardu", "Naran", "Murree", "Swat"]
budgets = ["50k", "50000", "80 thousand", "Rs 80,000", "100k"]
travellers = ["4 people", "four travellers", "group of 4", "2 friends", "5 persons"]
durations = ["3 days", "5 days", "a week", "4 nights", "2 days"]
interests = ["hiking", "camping", "nature", "adventure", "sightseeing"]
cities = ["Islamabad", "Lahore", "Karachi", "Rawalpindi", "Peshawar"]

templates = [
    "{DESTINATION} trip for {TRAVELLERS} with a budget of {BUDGET}, for {DURATION}. We enjoy {INTEREST}. Starting from {STARTING_CITY}.",
    "I want to visit {DESTINATION}. Our budget is {BUDGET} and we are {TRAVELLERS}. We like {INTEREST}. We have {DURATION}. Leaving from {STARTING_CITY}.",
    "Plan a trip to {DESTINATION} for {TRAVELLERS}. Budget {BUDGET}, duration {DURATION}, interests {INTEREST}, starting city {STARTING_CITY}.",
    "We are {TRAVELLERS} planning {DURATION} in {DESTINATION}. We love {INTEREST} and have {BUDGET}. We will depart from {STARTING_CITY}.",
    "Looking for a {DURATION} tour to {DESTINATION}, {TRAVELLERS}, spending {BUDGET}. Interested in {INTEREST}. From {STARTING_CITY}.",
    "{DESTINATION}, {TRAVELLERS}, {BUDGET}, {DURATION}, {INTEREST}, from {STARTING_CITY}.",
]

data = []

for _ in range(1500):
    slots = {
        "DESTINATION": random.choice(destinations),
        "BUDGET": random.choice(budgets),
        "TRAVELLERS": random.choice(travellers),
        "DURATION": random.choice(durations),
        "INTEREST": random.choice(interests),
        "STARTING_CITY": random.choice(cities)
    }

    template = random.choice(templates)
    text = template

    entities = []

    for key, value in slots.items():
        placeholder = "{" + key + "}"
        start = text.index(placeholder)
        text = text.replace(placeholder, value, 1)

        entities.append((start, start + len(value), key))

    # Recalculate entity offsets using final text
    entities = []

    for key, value in slots.items():
        start = text.index(value)
        entities.append((start, start + len(value), key))

    data.append((text, {"entities": entities}))

random.shuffle(data)

training_data = data[:1200]
testing_data = data[1200:]

optimizer = nlp.initialize()

for epoch in range(30):
    random.shuffle(training_data)
    losses = {}

    for batch in training_data:
        doc = nlp.make_doc(batch[0])
        example = Example.from_dict(doc, batch[1])
        nlp.update([example], sgd=optimizer, losses=losses)

    print(f"Epoch {epoch + 1}: {losses}")

nlp.to_disk("assets/ner_model")

print("\nModel saved in assets/ner_model")
print("Training samples:", len(training_data))
print("Testing samples:", len(testing_data))
