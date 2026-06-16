# This file is just to check if everything is set up correctly
# before running main.py and app.py

import os
import pandas as pd

print("Checking required files...")

required = ["data/food_data.csv", "data/population_data.csv"]

missing = False
for f in required:
    if os.path.exists(f):
        print(f, "- found")
    else:
        print(f, "- MISSING")
        missing = True

if missing:
    print("\nSome files are missing. Make sure the data folder is set up correctly.")
else:
    print("\nAll files found, loading data...")

    food = pd.read_csv("data/food_data.csv")
    pop = pd.read_csv("data/population_data.csv")

    print("food_data:", food.shape)
    print("population_data:", pop.shape)

    print("\nMissing values in food_data:")
    print(food.isnull().sum())

    print("\nMissing values in population_data:")
    print(pop.isnull().sum())

    print("\nStates in dataset:", food["STATE"].nunique())
    print("Years:", food["YEAR"].unique())
    print("Months:", sorted(food["MONTH"].unique()))

    print("\nSetup looks fine. You can now run main.py")