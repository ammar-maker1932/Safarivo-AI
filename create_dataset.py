
import pandas as pd
import random
import math
import os

# Reproducible dataset
random.seed(42)

# Destination cost assumptions (illustrative PKR values)
destinations = {
    "hunza": {
        "transport": 12000,
        "food": 1800,
        "other": 1000,
        "hotel": {
            "budget": 3000,
            "standard": 6000,
            "luxury": 12000
        }
    },
    "skardu": {
        "transport": 15000,
        "food": 2000,
        "other": 1200,
        "hotel": {
            "budget": 3500,
            "standard": 7000,
            "luxury": 14000
        }
    },
    "naran": {
        "transport": 8000,
        "food": 1600,
        "other": 800,
        "hotel": {
            "budget": 2500,
            "standard": 5000,
            "luxury": 10000
        }
    },
    "murree": {
        "transport": 5000,
        "food": 1800,
        "other": 700,
        "hotel": {
            "budget": 3000,
            "standard": 6000,
            "luxury": 11000
        }
    },
    "swat": {
        "transport": 7000,
        "food": 1500,
        "other": 700,
        "hotel": {
            "budget": 2500,
            "standard": 5000,
            "luxury": 9000
        }
    }
}

accommodations = ["budget", "standard", "luxury"]

rows = []

# Generate 3000 synthetic records
for _ in range(3000):

    destination = random.choice(list(destinations.keys()))
    days = random.randint(1, 10)
    travellers = random.randint(1, 8)
    accommodation = random.choice(accommodations)

    costs = destinations[destination]

    # Number of rooms (2 people per room)
    rooms = math.ceil(travellers / 2)

    # Hotel nights (one-day trip = zero nights)
    nights = max(days - 1, 0)

    # Calculate individual expenses
    transport_cost = travellers * costs["transport"]

    accommodation_cost = (
        rooms * nights * costs["hotel"][accommodation]
    )

    food_cost = travellers * days * costs["food"]

    other_cost = travellers * days * costs["other"]

    # Apply separate simulated variation (±5%)
    transport_cost = int(
        transport_cost * random.uniform(0.95, 1.05)
    )

    accommodation_cost = int(
        accommodation_cost * random.uniform(0.95, 1.05)
    )

    food_cost = int(
        food_cost * random.uniform(0.95, 1.05)
    )

    other_cost = int(
        other_cost * random.uniform(0.95, 1.05)
    )

    # Total is the sum of all four expenses
    total_cost = (
        transport_cost
        + accommodation_cost
        + food_cost
        + other_cost
    )

    row = {
        # Destination features
        "destination_hunza": int(destination == "hunza"),
        "destination_skardu": int(destination == "skardu"),
        "destination_naran": int(destination == "naran"),
        "destination_murree": int(destination == "murree"),
        "destination_swat": int(destination == "swat"),

        # Trip features
        "trip_days": days,
        "travellers": travellers,

        # Accommodation features
        "accommodation_budget": int(accommodation == "budget"),
        "accommodation_standard": int(accommodation == "standard"),
        "accommodation_luxury": int(accommodation == "luxury"),

        # AI prediction targets
        "transport_cost_pkr": transport_cost,
        "accommodation_cost_pkr": accommodation_cost,
        "food_cost_pkr": food_cost,
        "other_cost_pkr": other_cost,
        "estimated_total_pkr": total_cost
    }

    rows.append(row)

# Convert records into DataFrame
df = pd.DataFrame(rows)

# Save CSV file
os.makedirs("dataset", exist_ok=True)

df.to_csv(
    "dataset/travel_budget.csv",
    index=False
)

print("Dataset generated successfully!")
print("Total records:", len(df))
print("Dataset shape:", df.shape)

print("\nFirst 5 records:")
print(df.head())

print("\nDataset columns:")
print(df.columns.tolist())

print("\nChecking total cost calculation:")

check_total = (
    df["transport_cost_pkr"]
    + df["accommodation_cost_pkr"]
    + df["food_cost_pkr"]
    + df["other_cost_pkr"]
)

print(
    "All totals correct:",
    (check_total == df["estimated_total_pkr"]).all()
)

print("\nDataset saved at: dataset/travel_budget.csv")
