
import requests

URL = "http://127.0.0.1:5000/chat"

tests = [
    ("Hello", "greeting"),
    ("I want to visit Skardu", "destination_request"),
    ("We have 100k budget", "budget_provided"),
    ("We are 3 people", "travellers_provided"),
    ("Plan a 4 day trip", "duration_provided"),
    ("I love hiking and camping", "interest_provided"),
]

session_id = "automated_test"

print("\nSAFARIVO AI TESTING")
print("=" * 40)

for message, expected_intent in tests:

    response = requests.post(
        URL,
        json={
            "session_id": session_id,
            "message": message
        }
    )

    result = response.json()

    actual_intent = result.get("intent")

    status = "PASS" if actual_intent == expected_intent else "CHECK"

    print(f"\n{status}: {message}")
    print(f"Expected: {expected_intent}")
    print(f"Actual:   {actual_intent}")
    print(f"Reply:    {result.get('message')}")

print("\n" + "=" * 40)
print("FINAL MEMORY:")
print(result.get("memory"))
