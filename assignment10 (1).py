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










# ---------------------------------------------------
# Assignment 10 - Data Visualization III
# Iris Flower Dataset Visualization
# ---------------------------------------------------

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# ---------------------------------------------------
# Load Dataset
# ---------------------------------------------------

df = pd.read_csv("Iris.csv")

print("Iris Dataset Loaded Successfully")

# ---------------------------------------------------
# Display Dataset
# ---------------------------------------------------

print("\nFirst 5 Rows:\n")

print(df.head())

# ---------------------------------------------------
# Dataset Information
# ---------------------------------------------------

print("\nDataset Information:\n")

print(df.info())

# ---------------------------------------------------
# Statistical Information
# ---------------------------------------------------

print("\nStatistical Summary:\n")

print(df.describe())

# ---------------------------------------------------
# Check Missing Values
# ---------------------------------------------------

print("\nMissing Values:\n")

print(df.isnull().sum())

# ---------------------------------------------------
# Rename Columns
# ---------------------------------------------------

df.columns = [
    'Id',
    'sepal_length',
    'sepal_width',
    'petal_length',
    'petal_width',
    'species'
]

# ---------------------------------------------------
# Display Features and their Types
# ---------------------------------------------------

print("\n----------- FEATURES AND TYPES -----------\n")

print("1. sepal_length  : Numeric")

print("2. sepal_width   : Numeric")

print("3. petal_length  : Numeric")

print("4. petal_width   : Numeric")

print("5. species       : Nominal / Categorical")

print("\nDatatype of Columns:\n")

print(df.dtypes)

# ---------------------------------------------------
# Histogram of Sepal Length
# ---------------------------------------------------

plt.figure(figsize=(6,5))

sns.histplot(
    x=df['sepal_length'],
    kde=True
)

plt.title("Histogram of Sepal Length")

plt.xlabel("Sepal Length")

plt.ylabel("Count")

plt.show()

# ---------------------------------------------------
# Histogram of Sepal Width
# ---------------------------------------------------

plt.figure(figsize=(6,5))

sns.histplot(
    x=df['sepal_width'],
    kde=True
)

plt.title("Histogram of Sepal Width")

plt.xlabel("Sepal Width")

plt.ylabel("Count")

plt.show()

# ---------------------------------------------------
# Histogram of Petal Length
# ---------------------------------------------------

plt.figure(figsize=(6,5))

sns.histplot(
    x=df['petal_length'],
    kde=True
)

plt.title("Histogram of Petal Length")

plt.xlabel("Petal Length")

plt.ylabel("Count")

plt.show()

# ---------------------------------------------------
# Histogram of Petal Width
# ---------------------------------------------------

plt.figure(figsize=(6,5))

sns.histplot(
    x=df['petal_width'],
    kde=True
)

plt.title("Histogram of Petal Width")

plt.xlabel("Petal Width")

plt.ylabel("Count")

plt.show()

# ---------------------------------------------------
# Boxplot of Sepal Length
# ---------------------------------------------------

plt.figure(figsize=(6,5))

sns.boxplot(
    x=df['sepal_length']
)

plt.title("Boxplot of Sepal Length")

plt.show()

# ---------------------------------------------------
# Boxplot of Sepal Width
# ---------------------------------------------------

plt.figure(figsize=(6,5))

sns.boxplot(
    x=df['sepal_width']
)

plt.title("Boxplot of Sepal Width")

plt.show()

# ---------------------------------------------------
# Boxplot of Petal Length
# ---------------------------------------------------

plt.figure(figsize=(6,5))

sns.boxplot(
    x=df['petal_length']
)

plt.title("Boxplot of Petal Length")

plt.show()

# ---------------------------------------------------
# Boxplot of Petal Width
# ---------------------------------------------------

plt.figure(figsize=(6,5))

sns.boxplot(
    x=df['petal_width']
)

plt.title("Boxplot of Petal Width")

plt.show()

# ---------------------------------------------------
# Groupwise Boxplot : Sepal Length
# ---------------------------------------------------

plt.figure(figsize=(8,5))

sns.boxplot(
    x='species',
    y='sepal_length',
    data=df
)

plt.title("Sepal Length by Species")

plt.show()

# ---------------------------------------------------
# Groupwise Boxplot : Petal Length
# ---------------------------------------------------

plt.figure(figsize=(8,5))

sns.boxplot(
    x='species',
    y='petal_length',
    data=df
)

plt.title("Petal Length by Species")

plt.show()

# ---------------------------------------------------
# Observations / Inference
# ---------------------------------------------------

print("\n----------- OBSERVATIONS -----------\n")

print("1. All feature columns are numeric except species.")

print("2. Species column is categorical/nominal.")

print("3. Petal length and petal width show clear differences among species.")

print("4. Iris-setosa has smaller petal dimensions.")

print("5. Some outliers are present in sepal width.")

print("6. Histogram helps understand feature distribution.")

print("7. Boxplot helps identify median, quartiles and outliers.")