
import pandas as pd

packages = pd.read_csv("dataset/tour_packages.csv")

budget = int(input("Enter total budget (PKR): "))
travellers = int(input("Enter number of travellers: "))
interests = input("Enter interests (e.g. hiking nature): ").lower().split()

print("\nRecommended Packages:\n")

found = False

for _, package in packages.iterrows():

    total_cost = package["price_per_person"] * travellers

    package_interests = package["interests"].lower().split()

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
