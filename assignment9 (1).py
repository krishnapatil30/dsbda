#python3 --version
#//pip install ahe ki nahi check krnasathi
'''pip --version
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











# ---------------------------------------------------
# Assignment 9 : Data Visualization II
# Titanic Dataset Visualization
# ---------------------------------------------------

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# ---------------------------------------------------
# Load Dataset
# ---------------------------------------------------

df = pd.read_csv("titanic_data.csv")

print("Titanic Dataset Loaded Successfully")

# ---------------------------------------------------
# Display First 5 Rows
# ---------------------------------------------------

print("\nFirst 5 Rows:\n")
print(df.head())

# ---------------------------------------------------
# Dataset Information
# ---------------------------------------------------

print("\nDataset Shape:", df.shape)

print("\nColumn Names:\n")
print(df.columns)

print("\nMissing Values:\n")
print(df.isnull().sum())

# ---------------------------------------------------
# Fill Missing Values
# ---------------------------------------------------

df['Age'] = df['Age'].fillna(df['Age'].median())

print("\nMissing Values After Filling:\n")
print(df.isnull().sum())

# ---------------------------------------------------
# Count Plot
# ---------------------------------------------------

plt.figure(figsize=(6,5))

sns.countplot(x='Survived', data=df)

plt.title("Count Plot of Survival")

plt.show()

# ---------------------------------------------------
# Pie Chart
# ---------------------------------------------------

df['Sex'].value_counts().plot(
    kind='pie',
    autopct='%1.2f%%'
)

plt.title("Male and Female Passengers")

plt.ylabel("")

plt.show()

# ---------------------------------------------------
# Histogram of Age
# ---------------------------------------------------

plt.figure(figsize=(6,5))

plt.hist(df['Age'], bins=10)

plt.title("Histogram of Age")

plt.xlabel("Age")

plt.ylabel("Count")

plt.show()

# ---------------------------------------------------
# Distplot / Histplot
# ---------------------------------------------------

sns.histplot(df['Age'], kde=True)

plt.title("Distribution Plot of Age")

plt.show()

# ---------------------------------------------------
# Scatter Plot
# ---------------------------------------------------

plt.figure(figsize=(6,5))

sns.scatterplot(
    x='Age',
    y='Fare',
    hue='Sex',
    data=df
)

plt.title("Scatter Plot of Age vs Fare")

plt.show()

# ---------------------------------------------------
# Bar Plot
# ---------------------------------------------------

plt.figure(figsize=(6,5))

sns.barplot(
    x='Pclass',
    y='Fare',
    hue='Sex',
    data=df
)

plt.title("Bar Plot of Passenger Class and Fare")

plt.show()

# ---------------------------------------------------
# Box Plot
# Problem Statement Main Plot
# ---------------------------------------------------

plt.figure(figsize=(8,6))

sns.boxplot(
    x='Sex',
    y='Age',
    hue='Survived',
    data=df
)

plt.title("Age Distribution by Gender and Survival")

plt.xlabel("Gender")

plt.ylabel("Age")

plt.show()

# ---------------------------------------------------
# Heatmap
# ---------------------------------------------------

ct = pd.crosstab(df['Pclass'], df['Survived'])

sns.heatmap(ct, annot=True, fmt='d')

plt.title("Heatmap of Pclass vs Survived")

plt.show()

# ---------------------------------------------------
# Observations
# ---------------------------------------------------

print("\n----------- OBSERVATIONS -----------\n")

print("1. Female passengers survived more compared to male passengers.")

print("2. Most passengers were between age 20 to 40 years.")

print("3. Children had higher survival chances.")

print("4. Male passengers show more age outliers.")

print("5. First class passengers paid higher fare.")

print("6. Heatmap shows survival count according to passenger class.")

print("7. Boxplot helps identify median, quartiles and outliers.")