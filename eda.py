
# ==========================================================
# GHARQEEMAT - EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================================

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# Import dataset loading function
from load_data import load_data


# ----------------------------------------------------------
# PART 1: LOAD DATASET
# ----------------------------------------------------------

print("\nLoading GharQeemat dataset...")

df = load_data()

print("\nDataset loaded successfully!")


# ----------------------------------------------------------
# PART 2: CREATE FIGURES FOLDER
# ----------------------------------------------------------

# Create figures folder if it does not already exist
os.makedirs("figures", exist_ok=True)

print("\nFigures folder is ready!")


# ----------------------------------------------------------
# PART 3: BASIC DATASET EXPLORATION
# ----------------------------------------------------------

print("\n========== FIRST FIVE RECORDS ==========")
print(df.head())

print("\n========== DATASET SHAPE ==========")
print("Rows and columns:", df.shape)

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

print("\n========== DATASET INFORMATION ==========")
df.info()


# ----------------------------------------------------------
# PART 4: MISSING VALUES
# ----------------------------------------------------------

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())


# ----------------------------------------------------------
# PART 5: DUPLICATE RECORDS
# ----------------------------------------------------------

print("\n========== DUPLICATE RECORDS ==========")
print("Total duplicate rows:", df.duplicated().sum())


# ----------------------------------------------------------
# PART 6: NUMERICAL STATISTICS
# ----------------------------------------------------------

print("\n========== NUMERICAL STATISTICS ==========")
print(df.describe())


# ----------------------------------------------------------
# PART 7: PROPERTY PURPOSE ANALYSIS
# ----------------------------------------------------------

print("\n========== PROPERTY PURPOSE ==========")
print(df["purpose"].value_counts())


# ----------------------------------------------------------
# PART 8: PROPERTY TYPE ANALYSIS
# ----------------------------------------------------------


print("\n========== PROPERTY TYPES ==========")
print(df["property_type"].value_counts())


# ----------------------------------------------------------
# PART 9: CITY ANALYSIS
# ----------------------------------------------------------


print("\n========== PROPERTIES BY CITY ==========")
print(df["city"].value_counts())


# Data visualisation: charts of price distribution, top cities, property types and price outliers


# ----------------------------------------------------------
# PART 10: PROPERTY PRICE DISTRIBUTION
# ----------------------------------------------------------


# Use positive prices for logarithmic plotting
valid_prices = df.loc[df["price"] > 0, "price"]

plt.figure(figsize=(9, 5))

plt.hist(
    np.log10(valid_prices),
    bins=40
)


plt.title("Distribution of Property Prices")
plt.xlabel("Log10 of Property Price")
plt.ylabel("Number of Properties")

plt.tight_layout()

# Save graph inside figures folder
plt.savefig(
    "figures/price_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


# ----------------------------------------------------------
# PART 11: PROPERTY LISTINGS BY CITY
# ----------------------------------------------------------


plt.figure(figsize=(9, 5))

df["city"].value_counts().head(10).plot(kind="bar")

plt.title("Top 10 Cities by Property Listings")
plt.xlabel("City")
plt.ylabel("Number of Properties")

plt.xticks(rotation=45)

plt.tight_layout()

# Save graph inside figures folder
plt.savefig(
    "figures/city_listings.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


# ----------------------------------------------------------
# PART 12: PROPERTY TYPE DISTRIBUTION
# ----------------------------------------------------------


plt.figure(figsize=(9, 5))

df["property_type"].value_counts().plot(kind="bar")

plt.title("Property Listings by Type")
plt.xlabel("Property Type")
plt.ylabel("Number of Properties")

plt.xticks(rotation=45)

plt.tight_layout()

# Save graph inside figures folder
plt.savefig(
    "figures/property_types.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


# ----------------------------------------------------------
# PART 13: PROPERTY PRICE OUTLIERS
# ----------------------------------------------------------

plt.figure(figsize=(9, 5))

plt.boxplot(
    valid_prices,
    vert=False
)


plt.title("Property Price Box Plot")
plt.xlabel("Property Price")

plt.tight_layout()


# Save graph inside figures folder
plt.savefig(
    "figures/price_boxplot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


# ----------------------------------------------------------
# EDA COMPLETED
# ----------------------------------------------------------

print("\nAll four figures saved successfully!")
print("Check the figures folder in your project.")

print("\n========== EDA COMPLETED ==========")
