# --- Iris Dataset Analysis - Assignment ---

# --- First we Import the necessary libraries ---
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --- Task 1: Load and Explore the Dataset ---

try:
    # Load dataset from local CSV
    df = pd.read_csv("iris.csv")
    print("Dataset loaded successfully!\n")
except FileNotFoundError:
    print("iris.csv not found. Please check the file path.")
    exit()

# Display first 5 rows
print("First 5 rows of dataset:")
print(df.head(), "\n")

# Check dataset info
print("Dataset Info:")
print(df.info(), "\n")

# Check for missing values
print("Missing values in dataset:")
print(df.isnull().sum(), "\n")

# Clean data: (if missing values existed, we’d drop or fill them)
df = df.dropna()

# --- Task 2: Basic Data Analysis ---

# Basic statistics
print("Summary Statistics:")
print(df.describe(), "\n")

# Grouping by species and finding mean of numerical columns
grouped = df.groupby("species").mean(numeric_only=True)
print("Mean values by species:")
print(grouped, "\n")

# Interesting finding
print("Observation: Setosa flowers tend to have smaller petals compared to Versicolor and Virginica.\n")

# --- Task 3: Data Visualization ---

# 1. Line Chart - Petal length over index (not time-series, but demonstration)
plt.figure(figsize=(8,5))
plt.plot(df.index, df["petal_length"], label="Petal Length", color="blue")
plt.title("Line Chart of Petal Length")
plt.xlabel("Index")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart - Average petal length per species
plt.figure(figsize=(8,5))
sns.barplot(x="species", y="petal_length", data=df, estimator="mean")
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram - Distribution of Sepal Length
plt.figure(figsize=(8,5))
plt.hist(df["sepal_length"], bins=15, edgecolor="black")
plt.title("Histogram of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot - Sepal Length vs Petal Length
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal_length", y="petal_length", hue="species", data=df)
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.show()
