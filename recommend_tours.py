
import pandas as pd

packages = pd.read_csv("dataset/tour_packages.csv")

try:
    budget = int(input("Enter total budget (PKR): ").replace(",", "").strip())
    travellers = int(input("Enter number of travellers: ").strip())
except ValueError:
    print("Please enter valid numeric values for budget and travellers.")
    raise SystemExit(1)

if budget <= 0 or travellers <= 0:
    print("Budget and travellers must be positive numbers.")
    raise SystemExit(1)

interests = input("Enter interests (e.g. hiking nature): ").lower().replace(",", " ").split()

print("\nRecommended Packages:\n")

found = False

for _, package in packages.iterrows():

    total_cost = package["price_per_person"] * travellers

    package_interests = package["interests"].lower().replace(",", " ").split()

    matched = set(interests).intersection(package_interests)

    if total_cost <= budget and matched:

        found = True

        print("Destination:", package["destination"])
        print("Days:", package["days"])
        print("Estimated Group Cost:", total_cost, "PKR")
        print("Matching Interests:", ", ".join(matched))
        print("-" * 30)

if not found:
    print("No matching packages found within your budget.")
