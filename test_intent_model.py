import pickle

with open("assets/intent_model.pkl", "rb") as file:
    model = pickle.load(file)

print("Safarivo Intent Model Test")
print("Type exit to stop\n")

while True:
    text = input("You: ")

    if text.lower() == "exit":
        break

    prediction = model.predict([text])[0]
    print("Predicted Intent:", prediction)