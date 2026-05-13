'''python3 --version
//pip install ahe ki nahi check krnasathi
pip --version
sudo apt update
sudo apt install python3-pip

//environment sathi
sudo apt update
sudo apt install python3-venv python3-full
mkdir dsbda
cd dsbda
python3 -m venv myenv
source myenv/bin/activate

//library install
pip install pandas numpy matplotlib nltk seaborn scikit-learn 

//sublime install 
wget -qO - https://download.sublimetext.com/sublimehq-pub.gpg | gpg --dearmor | sudo tee /usr/share/keyrings/sublimehq-archive.gpg > /dev/null
echo "deb [signed-by=/usr/share/keyrings/sublimehq-archive.gpg] https://download.sublimetext.com/ apt/stable/" | sudo tee /etc/apt/sources.list.d/sublime-text.list
sudo apt update
sudo apt install sublime-text

'''











# =====================================================
# Assignment 8
# Data Visualization using Titanic Dataset
# =====================================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# Ignore Warnings
warnings.filterwarnings("ignore")

# Set Style
sns.set(style="darkgrid")

# =====================================================
# Load Titanic Dataset
# =====================================================

# Using Seaborn Inbuilt Dataset
dataset = sns.load_dataset('titanic')

print("Titanic Dataset Loaded Successfully\n")

# =====================================================
# Display Dataset Information
# =====================================================

print("First 5 Rows:\n")
print(dataset.head())

print("\nShape of Dataset:")
print(dataset.shape)

print("\nColumn Names:")
print(dataset.columns)

print("\nData Types:")
print(dataset.dtypes)

# =====================================================
# Missing Values
# =====================================================

print("\nMissing Values:\n")
print(dataset.isnull().sum())

# =====================================================
# Fill Missing Values
# =====================================================

dataset['age'] = dataset['age'].fillna(dataset['age'].median())

print("\nMissing Values After Filling:\n")
print(dataset.isnull().sum())

# =====================================================
# Statistical Information
# =====================================================

print("\nStatistical Information:\n")
print(dataset.describe())

# =====================================================
# Correlation Heatmap
# =====================================================

plt.figure(figsize=(12,8))

sns.heatmap(
    dataset.corr(numeric_only=True),
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")

plt.show()

# =====================================================
# Histogram of Fare with KDE
# =====================================================

plt.figure(figsize=(8,5))

sns.histplot(
    dataset['fare'],
    kde=True
)

plt.title("Histogram of Fare with KDE")

plt.xlabel("Fare")

plt.ylabel("Count")

plt.show()

# =====================================================
# Histogram of Fare without KDE
# =====================================================

plt.figure(figsize=(8,5))

sns.histplot(
    dataset['fare'],
    kde=False
)

plt.title("Histogram of Fare without KDE")

plt.xlabel("Fare")

plt.ylabel("Count")

plt.show()

# =====================================================
# Histogram of Fare with Bins
# =====================================================

plt.figure(figsize=(8,5))

sns.histplot(
    dataset['fare'],
    kde=False,
    bins=10
)

plt.title("Histogram of Fare with 10 Bins")

plt.xlabel("Fare")

plt.ylabel("Count")

plt.show()

# =====================================================
# Histogram of Age
# =====================================================

plt.figure(figsize=(8,5))

sns.histplot(
    dataset['age'],
    kde=True,
    bins=20
)

plt.title("Histogram of Age")

plt.xlabel("Age")

plt.ylabel("Count")

plt.show()

# =====================================================
# Fare Distribution by Passenger Class
# =====================================================

plt.figure(figsize=(8,5))

sns.histplot(
    data=dataset,
    x='fare',
    hue='class',
    multiple='stack'
)

plt.title("Fare Distribution by Passenger Class")

plt.xlabel("Fare")

plt.ylabel("Count")

plt.show()

# =====================================================
# Survival Count Plot
# =====================================================

plt.figure(figsize=(6,5))

sns.countplot(
    data=dataset,
    x='survived'
)

plt.title("Survival Count")

plt.xlabel("Survived")

plt.ylabel("Count")

plt.show()

# =====================================================
# Gender Count Plot
# =====================================================

plt.figure(figsize=(6,5))

sns.countplot(
    data=dataset,
    x='sex'
)

plt.title("Gender Count")

plt.xlabel("Gender")

plt.ylabel("Count")

plt.show()

# =====================================================
# Program End
# =====================================================

print("\nVisualization Completed Successfully")