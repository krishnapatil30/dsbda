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
sudo apt install sublime-text'''






# ============================================
# Assignment 1 : Data Wrangling using Python
# ============================================

# Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler

# ============================================
# Step 1 : Load Dataset
# ============================================

df = pd.read_csv("Placement_data_full_class.csv")

print("Dataset Loaded Successfully\n")

# ============================================
# Step 2 : Display Dataset
# ============================================

print("First 5 Rows of Dataset:\n")
print(df.head())

print("\nLast 5 Rows of Dataset:\n")
print(df.tail())

# ============================================
# Step 3 : Shape of Dataset
# ============================================

print("\nShape of Dataset:")
print(df.shape)

# ============================================
# Step 4 : Dataset Information
# ============================================

print("\nDataset Information:")
print(df.info())

# ============================================
# Step 5 : Column Names
# ============================================

print("\nColumn Names:")
print(df.columns)

# ============================================
# Step 6 : Data Types
# ============================================

print("\nData Types:")
print(df.dtypes)

# ============================================
# Step 7 : Missing Values
# ============================================

print("\nMissing Values:")
print(df.isnull().sum())

# ============================================
# Step 8 : Statistical Summary
# ============================================

print("\nStatistical Summary:")
print(df.describe())

# ============================================
# Step 9 : Fill Missing Values
# ============================================

# Fill missing salary values with mean
df['salary'] = df['salary'].fillna(df['salary'].mean())

print("\nMissing Values After Filling:")
print(df.isnull().sum())

# ============================================
# Step 10 : Convert Data Type
# ============================================

df['salary'] = df['salary'].astype(int)

print("\nSalary Datatype After Conversion:")
print(df['salary'].dtype)

# ============================================
# Step 11 : Convert Categorical Data
# ============================================

encoder = LabelEncoder()

categorical_columns = [
    'gender',
    'ssc_b',
    'hsc_b',
    'hsc_s',
    'degree_t',
    'workex',
    'specialisation',
    'status'
]

for col in categorical_columns:
    df[col] = encoder.fit_transform(df[col])

print("\nCategorical Columns Converted to Numerical:")
print(df[categorical_columns].head())

# ============================================
# Step 12 : Data Normalization
# ============================================

scaler = MinMaxScaler()

numeric_columns = [
    'ssc_p',
    'hsc_p',
    'degree_p',
    'etest_p',
    'mba_p',
    'salary'
]

df[numeric_columns] = scaler.fit_transform(df[numeric_columns])

print("\nNormalized Data:")
print(df[numeric_columns].head())

# ============================================
# Step 13 : Standardization
# ============================================

std_scaler = StandardScaler()

df[numeric_columns] = std_scaler.fit_transform(df[numeric_columns])

print("\nStandardized Data:")
print(df[numeric_columns].head())

# ============================================
# Step 14 : Correlation Matrix
# ============================================

print("\nCorrelation Matrix:\n")
print(df.corr())

# ============================================
# Step 15 : Heatmap
# ============================================

plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), annot=True)
plt.title("Correlation Heatmap")
plt.show()

# ============================================
# Step 16 : Histogram
# ============================================

df.hist(figsize=(12,10))
plt.show()

# ============================================
# Step 17 : Final Processed Dataset
# ============================================

print("\nFinal Processed Dataset:\n")
print(df.head())

# ============================================
# End of Program
# ============================================