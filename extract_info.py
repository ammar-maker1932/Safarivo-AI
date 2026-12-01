
import re
import pickle

with open("assets/intent_model.pkl", "rb") as file:
    intent_model = pickle.load(file)

memory = {}

destinations = ["hunza", "skardu", "naran", "murree", "swat"]
interests_list = ["hiking", "adventure", "camping", "nature", "sightseeing"]

def extract_information(text):
    info = {}
    text_lower = text.lower()

    budget = re.search(r'\b\d+\b', text)
    if budget and any(word in text_lower for word in ["budget", "rs", "pkr", "rupees"]):
        info["budget"] = int(budget.group())

    people = re.search(
        r'(\d+)\s*(people|persons|travellers|travelers|members)',
        text_lower
    )
    if people:
        info["travellers"] = int(people.group(1))

    for destination in destinations:
        if destination in text_lower:
            info["destination"] = destination.title()

    for interest in interests_list:
        if interest in text_lower:
            info.setdefault("interests", []).append(interest)

    return info


print("Safarivo AI Travel Planner")
print("Tell me about your trip. Type exit to stop.\n")

while True:
    text = input("You: ")

    if text.lower() == "exit":
        break

    intent = intent_model.predict([text])[0]
    result = extract_information(text)
    memory.update(result)

    print("Detected Intent:", intent)

    if "destination" not in memory:
        print("AI: Which destination would you like to visit?")

    elif "budget" not in memory:
        print("AI: What is your total travel budget in PKR?")

    elif "travellers" not in memory:
        print("AI: How many people are travelling?")

    elif "interests" not in memory:
        print("AI: What activities do you enjoy, such as hiking or nature?")

    else:
        print("\nAI: Here is your trip information:")
        print(memory)
        print("AI: I have collected your travel details!")
        print("You can add more information anytime.")

    print("Memory:", memory)
    print("-" * 40)
