from app import app


def assert_ok():
    client = app.test_client()

    # 1. Health, packages, and dual-mode home route
    r_html = client.get("/", headers={"Accept": "text/html"})
    assert r_html.status_code == 200 and b"Safarivo AI" in r_html.data, "HTML UI failed"

    r_api = client.get("/", headers={"Accept": "application/json"})
    assert r_api.status_code == 200 and b"Safarivo Python AI is running!" in r_api.data, "API home failed"

    r_health = client.get("/health").get_json()
    assert r_health["status"] == "ok" and r_health["intent_model_loaded"] and r_health["budget_estimator_loaded"]

    # 2. Original 6-step conversation flow (matching test_ai.py)
    sid = "t_seq"
    steps = [
        ("Hello", "greeting"),
        ("I want to visit Skardu", "destination_request"),
        ("We have 100k budget", "budget_provided"),
        ("We are 3 people", "travellers_provided"),
        ("Plan a 4 day trip", "duration_provided"),
        ("I love hiking and camping", "interest_provided"),
    ]
    for msg, exp in steps:
        res = client.post("/chat", json={"session_id": sid, "message": msg})
        assert res.status_code == 200
        data = res.get_json()
        assert data["intent"] == exp, f"Expected {exp}, got {data['intent']} for {msg!r}"

    final_mem = data["memory"]
    assert final_mem["destination"] == "Skardu"
    assert final_mem["budget"] == 100000
    assert final_mem["travellers"] == 3
    assert final_mem["duration"] == 4
    assert set(final_mem["interests"]) == {"hiking", "camping"}
    assert len(data["recommendations"]) >= 1

    # 3. Word-based numbers & bare replies (anti-loop test!)
    sid2 = "t_words"
    client.post("/chat", json={"session_id": sid2, "message": "Hunza"})
    r_b = client.post("/chat", json={"session_id": sid2, "message": "Around fifty thousand rupees"}).get_json()
    assert r_b["memory"]["budget"] == 50000, f"Word budget failed: {r_b}"
    r_t = client.post("/chat", json={"session_id": sid2, "message": "four"}).get_json()
    assert r_t["memory"]["travellers"] == 4, f"Word travellers failed: {r_t}"
    r_d = client.post("/chat", json={"session_id": sid2, "message": "five"}).get_json()
    assert r_d["memory"]["duration"] == 5, f"Word duration failed: {r_d}"
    r_i = client.post("/chat", json={"session_id": sid2, "message": "lakes and photography"}).get_json()
    assert "nature" in r_i["memory"]["interests"] and "sightseeing" in r_i["memory"]["interests"]

    # 4. Out-of-range budget validation (never silent ignore)
    sid3 = "t_val"
    client.post("/chat", json={"session_id": sid3, "message": "Naran"})
    r_low = client.post("/chat", json={"session_id": sid3, "message": "50"}).get_json()
    assert "50,000 PKR" in r_low["message"] and r_low["memory"]["budget"] is None

    # 5. Anti-loop unclear input escalation
    r_bad1 = client.post("/chat", json={"session_id": sid3, "message": "blablabla"}).get_json()
    assert r_bad1["memory"]["retries"]["budget"] == 1
    assert len(r_bad1["options"]) > 0
    r_bad2 = client.post("/chat", json={"session_id": sid3, "message": "xyzxyz"}).get_json()
    assert r_bad2["memory"]["retries"]["budget"] == 2

    # 6. Help, budget estimation, itinerary, gratitude, reset
    r_help = client.post("/chat", json={"session_id": sid3, "message": "How does this work?"}).get_json()
    assert r_help["intent"] == "help_request" and len(r_help["options"]) > 0

    r_est = client.post("/chat", json={"session_id": sid3, "message": "How much will Naran cost?"}).get_json()
    assert r_est["intent"] == "budget_estimate_request" and r_est["budget_estimate"] is not None

    r_itin = client.post("/chat", json={"session_id": sid3, "message": "Make a travel itinerary"}).get_json()
    assert r_itin["intent"] == "itinerary_request" and r_itin["itinerary"] is not None

    r_thx = client.post("/chat", json={"session_id": sid3, "message": "Thank you so much"}).get_json()
    assert r_thx["intent"] == "gratitude"

    r_rst = client.post("/chat", json={"session_id": sid3, "message": "Start over"}).get_json()
    assert r_rst["intent"] == "reset_request" and r_rst["memory"]["destination"] is None

    # 7. One-shot full query & closest fallback when strict criteria are tight
    sid4 = "t_oneshot"
    r_one = client.post(
        "/chat",
        json={"session_id": sid4, "message": "Hunza for 2 people, 2 days, 30k budget, camping"},
    ).get_json()
    assert r_one["progress"]["completed"] == 5
    assert len(r_one["recommendations"]) >= 1
    assert r_one["recommendations"][0]["match_type"] == "closest"

    # 8. Edit single slot via /update-memory
    r_upd = client.post(
        "/update-memory",
        json={"session_id": sid4, "field": "budget", "value": 80000},
    ).get_json()
    assert r_upd["memory"]["budget"] == 80000

    # 9. Standalone endpoints /estimate-budget, /itinerary, /packages, /reset
    assert client.post("/estimate-budget", json={"destination": "Hunza", "days": 4, "travellers": 3}).status_code == 200
    assert client.post("/itinerary", json={"destination": "Swat", "days": 4}).status_code == 200
    assert client.get("/packages").status_code == 200
    assert client.post("/reset", json={"session_id": sid4}).status_code == 200

    print("ALL COMPREHENSIVE TESTS PASSED!")


if __name__ == "__main__":
    assert_ok()
