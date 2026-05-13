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
# Data Analytics I
# Linear Regression using Boston Housing Dataset
# ---------------------------------------------------

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# ---------------------------------------------------
# Function to Detect and Remove Outliers
# ---------------------------------------------------

def DetectOutlier(df, var):

    Q1 = df[var].quantile(0.25)
    Q3 = df[var].quantile(0.75)

    IQR = Q3 - Q1

    high = Q3 + 1.5 * IQR
    low = Q1 - 1.5 * IQR

    print("\nVariable:", var)

    print("Highest allowed value:", high)

    print("Lowest allowed value:", low)

    count = df[(df[var] > high) |
               (df[var] < low)][var].count()

    print("Total outliers:", count)

    # Remove Outliers
    df = df[(df[var] >= low) &
            (df[var] <= high)]

    print("Outliers removed successfully")

    return df

# ---------------------------------------------------
# Function to Draw Boxplot
# ---------------------------------------------------

def DrawBoxPlot(df, msg):

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    fig.suptitle(msg)

    sns.boxplot(data=df, x='rm', ax=axes[0])

    sns.boxplot(data=df, x='lstat', ax=axes[1])

    plt.tight_layout()

    plt.show()

# ---------------------------------------------------
# Load Dataset
# ---------------------------------------------------

df = pd.read_csv("BostonHousing.csv")

print("Boston Housing Dataset Loaded Successfully")

# ---------------------------------------------------
# Menu Driven Program
# ---------------------------------------------------

choice = 1

while(choice != 9):

    print("\n----------- MENU -----------")

    print("1. Display Dataset Information")

    print("2. Find Missing Values")

    print("3. Detect and Remove Outliers")

    print("4. Find Correlation Matrix")

    print("5. Train and Test Linear Regression Model")

    print("6. Predict Housing Price")

    print("7. Reload Dataset")

    print("8. Display Statistical Information")

    print("9. Exit")

    choice = int(input("Enter your choice: "))

    # ---------------------------------------------------
    # Choice 1 : Dataset Information
    # ---------------------------------------------------

    if choice == 1:

        print("\nFirst 5 Rows:\n")

        print(df.head())

        print("\nColumns:\n")

        print(df.columns)

        print("\nShape of Dataset:")

        print(df.shape)

        print("\nData Types:\n")

        print(df.dtypes)

    # ---------------------------------------------------
    # Choice 2 : Missing Values
    # ---------------------------------------------------

    elif choice == 2:

        print("\nMissing Values:\n")

        print(df.isnull().sum())

    # ---------------------------------------------------
    # Choice 3 : Detect and Remove Outliers
    # ---------------------------------------------------

    elif choice == 3:

        Column_Name = ['rm', 'lstat']

        DrawBoxPlot(df, "Before Removing Outliers")

        print("\nDetecting Outliers...\n")

        for var in Column_Name:

            df = DetectOutlier(df, var)

        DrawBoxPlot(df, "After Removing Outliers")

    # ---------------------------------------------------
    # Choice 4 : Correlation Matrix
    # ---------------------------------------------------

    elif choice == 4:

        plt.figure(figsize=(12, 8))

        sns.heatmap(df.corr(), annot=True)

        plt.title("Correlation Matrix")

        plt.show()

    # ---------------------------------------------------
    # Choice 5 : Train and Test Linear Regression
    # ---------------------------------------------------

    elif choice == 5:

        # Independent Variables
        X = df[['rm', 'lstat']]

        # Dependent Variable
        y = df['medv']

        # Split Dataset
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=0
        )

        print("\nX_train:\n")

        print(X_train)

        print("\nX_test:\n")

        print(X_test)

        # Create Model
        model = LinearRegression()

        # Train Model
        model.fit(X_train, y_train)

        # Prediction
        y_pred = model.predict(X_test)

        print("\nPredicted Values:\n")

        print(y_pred)

        print("\nActual Values:\n")

        print(y_test)

        # Model Accuracy
        print("\nModel Score:")

        print(model.score(X_test, y_test))

        # Mean Absolute Error
        print("\nMean Absolute Error:")

        print(mean_absolute_error(y_test, y_pred))

    # ---------------------------------------------------
    # Choice 6 : Predict Housing Price
    # ---------------------------------------------------

    elif choice == 6:

        # Independent Variables
        X = df[['rm', 'lstat']]

        # Dependent Variable
        y = df['medv']

        # Split Dataset
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=0
        )

        # Create Model
        model = LinearRegression()

        # Train Model
        model.fit(X_train, y_train)

        # User Input
        rm = float(input("Enter average number of rooms: "))

        lstat = float(input("Enter lower status population percentage: "))

        # Convert input into dataframe
        features = pd.DataFrame({
            'rm': [rm],
            'lstat': [lstat]
        })

        # Prediction
        prediction = model.predict(features)

        print("\nPredicted House Price:")

        print(prediction)

    # ---------------------------------------------------
    # Choice 7 : Reload Dataset
    # ---------------------------------------------------

    elif choice == 7:

        df = pd.read_csv("BostonHousing.csv")

        print("\nDataset Reloaded Successfully")

    # ---------------------------------------------------
    # Choice 8 : Statistical Information
    # ---------------------------------------------------

    elif choice == 8:

        print("\nStatistical Information:\n")

        print(df.describe())

    # ---------------------------------------------------
    # Exit
    # ---------------------------------------------------

    elif choice == 9:

        print("\nProgram Ended Successfully")

    else:

        print("\nInvalid Choice")