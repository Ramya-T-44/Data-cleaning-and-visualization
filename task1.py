# ==============================
# DATA CLEANING & VISUALIZATION
# ==============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create images folder automatically
os.makedirs("images", exist_ok=True)

# Loading  dataset
df = pd.read_csv("genz_social_media_usage_1M.csv")
# ------------------------------
# BASIC DATA EXPLORATION
# ------------------------------

print("FIRST 5 ROWS")
print(df.head())

print("\nDATASET SHAPE")
print(df.shape)

print("\nDATASET INFO")
print(df.info())

print("\nSTATISTICAL SUMMARY")
print(df.describe())

# ------------------------------
# CHECK MISSING VALUES
# ------------------------------

print("\nMISSING VALUES")
print(df.isnull().sum())

# Fill missing numeric values with mean
numeric_cols = df.select_dtypes(include=np.number).columns

for col in numeric_cols:
    df[col].fillna(df[col].mean(), inplace=True)

# ------------------------------
# CHECK DUPLICATES
# ------------------------------

print("\nDUPLICATE ROWS:", df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates()

# ------------------------------
# OUTLIER DETECTION
# ------------------------------

plt.figure(figsize=(8,5))

sns.boxplot(x=df['daily_usage_hours'])

plt.title("Outliers in Daily Usage Hours")

plt.savefig("images/outliers_boxplot.png")
plt.show()

# ------------------------------
# VISUALIZATION 1
# MOST USED PLATFORM
# ------------------------------

plt.figure(figsize=(10,5))

sns.countplot(x='primary_platform', data=df)

plt.title("Most Used Social Media Platform")

plt.xticks(rotation=45)

plt.savefig("images/outliers_boxplot.png")
plt.show()

# ------------------------------
# VISUALIZATION 2
# DAILY USAGE DISTRIBUTION
# ------------------------------

plt.figure(figsize=(8,5))

sns.histplot(df['daily_usage_hours'], bins=30, kde=True)

plt.title("Daily Usage Hours Distribution")

plt.savefig("images/outliers_boxplot.png")
plt.show()

# ------------------------------
# VISUALIZATION 3
# GENDER VS USAGE
# ------------------------------

plt.figure(figsize=(8,5))

sns.boxplot(
    x='gender',
    y='daily_usage_hours',
    data=df
)

plt.title("Gender vs Daily Usage Hours")

plt.savefig("images/outliers_boxplot.png")
plt.show()

# ------------------------------
# VISUALIZATION 4
# MENTAL HEALTH ANALYSIS
# ------------------------------

plt.figure(figsize=(8,5))

sns.scatterplot(
    x='daily_usage_hours',
    y='mental_health_score',
    data=df
)

plt.title("Usage Hours vs Mental Health Score")

plt.savefig("images/outliers_boxplot.png")
plt.show()

# ------------------------------
# VISUALIZATION 5
# ADDICTION LEVELS
# ------------------------------

plt.figure(figsize=(8,5))

sns.countplot(
    x='addiction_level',
    data=df
)

plt.title("Addiction Level Distribution")

plt.savefig("images/outliers_boxplot.png")
plt.show()

# ------------------------------
# CORRELATION HEATMAP
# ------------------------------

plt.figure(figsize=(10,6))

corr = df.select_dtypes(include=np.number).corr()

sns.heatmap(corr, annot=True, cmap='coolwarm')

plt.title("Correlation Heatmap")

plt.savefig("images/outliers_boxplot.png")
plt.show()

# ------------------------------
# PROJECT INSIGHTS
# ------------------------------

print("\n================ INSIGHTS ================\n")

print("1. Most users spend several hours daily on social media.")

print("2. Some platforms are significantly more popular among Gen Z users.")

print("3. Increased daily usage may affect mental health scores.")

print("4. Addiction levels vary among users.")

print("5. Correlation heatmap helps identify relationships between numerical features.")

print("\n=========== PROJECT COMPLETED ===========")