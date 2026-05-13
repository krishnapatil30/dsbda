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
# Data Analytics II
# Logistic Regression using Social_Network_Ads Dataset
# ---------------------------------------------------

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import classification_report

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

    # Remove outliers
    df = df[(df[var] >= low) &
            (df[var] <= high)]

    print("Outliers removed successfully")

    return df

# ---------------------------------------------------
# Function to Draw Boxplot
# ---------------------------------------------------

def DrawBoxplot(df, msg):

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    fig.suptitle(msg)

    sns.boxplot(data=df, x='Age', ax=axes[0])

    sns.boxplot(data=df, x='EstimatedSalary', ax=axes[1])

    plt.tight_layout()

    plt.show()

# ---------------------------------------------------
# Load Dataset
# ---------------------------------------------------

df = pd.read_csv("Social_Network_Ads.csv")

print("Social Network Ads Dataset Loaded Successfully")

# ---------------------------------------------------
# Drop User ID Column
# ---------------------------------------------------

df.drop(columns=['User ID'], inplace=True)

# ---------------------------------------------------
# Menu Driven Program
# ---------------------------------------------------

choice = 1

while(choice != 10):

    print("\n------------- MENU -------------")

    print("1. Display Dataset Information")

    print("2. Find Missing Values")

    print("3. Detect and Remove Outliers")

    print("4. Encoding using Label Encoder")

    print("5. Find Correlation Matrix")

    print("6. Apply Logistic Regression")

    print("7. Normalize Data and Apply Logistic Regression")

    print("8. Predict Purchased or Not")

    print("9. Reload Dataset")

    print("10. Exit")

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
    # Choice 3 : Outlier Detection
    # ---------------------------------------------------

    elif choice == 3:

        Column_Name = ['Age', 'EstimatedSalary']

        DrawBoxplot(df, "Before Removing Outliers")

        print("\nDetecting Outliers...\n")

        for var in Column_Name:

            df = DetectOutlier(df, var)

        DrawBoxplot(df, "After Removing Outliers")

    # ---------------------------------------------------
    # Choice 4 : Label Encoding
    # ---------------------------------------------------

    elif choice == 4:

        encoder = LabelEncoder()

        df['Gender'] = encoder.fit_transform(df['Gender'])

        print("\nEncoded Dataset:\n")

        print(df.head())

    # ---------------------------------------------------
    # Choice 5 : Correlation Matrix
    # ---------------------------------------------------

    elif choice == 5:

        plt.figure(figsize=(10, 8))

        sns.heatmap(df.corr(), annot=True)

        plt.title("Correlation Matrix")

        plt.show()

    # ---------------------------------------------------
    # Choice 6 : Logistic Regression
    # ---------------------------------------------------

    elif choice == 6:

        # Independent Variables
        X = df[['Age', 'EstimatedSalary']]

        # Dependent Variable
        y = df['Purchased']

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
        model = LogisticRegression()

        # Train Model
        model.fit(X_train, y_train)

        # Prediction
        y_pred = model.predict(X_test)

        print("\nActual Values:\n")

        print(y_test.values)

        print("\nPredicted Values:\n")

        print(y_pred)

        # Accuracy
        accuracy = accuracy_score(y_test, y_pred)

        print("\nAccuracy:")

        print(accuracy)

    # ---------------------------------------------------
    # Choice 7 : Normalize + Logistic Regression
    # ---------------------------------------------------

    elif choice == 7:

        # Independent Variables
        X = df[['Age', 'EstimatedSalary']]

        # Dependent Variable
        y = df['Purchased']

        # Split Dataset
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=0
        )

        # Standardization
        scaler = StandardScaler()

        X_train = scaler.fit_transform(X_train)

        X_test = scaler.transform(X_test)

        # Logistic Regression Model
        model1 = LogisticRegression()

        model1.fit(X_train, y_train)

        # Prediction
        y_pred = model1.predict(X_test)

        print("\nPredicted Values:\n")

        print(y_pred)

        # ---------------------------------------------------
        # Confusion Matrix
        # ---------------------------------------------------

        cm = confusion_matrix(y_test, y_pred)

        print("\nConfusion Matrix:\n")

        print(cm)

        # Heatmap
        plt.figure(figsize=(6, 5))

        sns.heatmap(cm,
                    annot=True,
                    cmap='Blues',
                    fmt='d')

        plt.title("Confusion Matrix")

        plt.xlabel("Predicted")

        plt.ylabel("Actual")

        plt.show()

        # ---------------------------------------------------
        # TP TN FP FN
        # ---------------------------------------------------

        TN = cm[0][0]

        FP = cm[0][1]

        FN = cm[1][0]

        TP = cm[1][1]

        print("\nTrue Positive (TP):", TP)

        print("True Negative (TN):", TN)

        print("False Positive (FP):", FP)

        print("False Negative (FN):", FN)

        # ---------------------------------------------------
        # Accuracy
        # ---------------------------------------------------

        accuracy = accuracy_score(y_test, y_pred)

        print("\nAccuracy:")

        print(accuracy)

        # ---------------------------------------------------
        # Error Rate
        # ---------------------------------------------------

        error_rate = 1 - accuracy

        print("\nError Rate:")

        print(error_rate)

        # ---------------------------------------------------
        # Precision
        # ---------------------------------------------------

        precision = precision_score(y_test, y_pred)

        print("\nPrecision:")

        print(precision)

        # ---------------------------------------------------
        # Recall
        # ---------------------------------------------------

        recall = recall_score(y_test, y_pred)

        print("\nRecall:")

        print(recall)

        # Classification Report
        print("\nClassification Report:\n")

        print(classification_report(y_test, y_pred))

    # ---------------------------------------------------
    # Choice 8 : Prediction
    # ---------------------------------------------------

    elif choice == 8:

        age = int(input("Enter Age: "))

        salary = int(input("Enter Estimated Salary: "))

        # Normalize input
        user_data = scaler.transform([[age, salary]])

        prediction = model1.predict(user_data)

        if prediction[0] == 1:

            print("\nCustomer Will Purchase Product")

        else:

            print("\nCustomer Will NOT Purchase Product")

    # ---------------------------------------------------
    # Choice 9 : Reload Dataset
    # ---------------------------------------------------

    elif choice == 9:

        df = pd.read_csv("Social_Network_Ads.csv")

        df.drop(columns=['User ID'], inplace=True)

        print("\nDataset Reloaded Successfully")

    # ---------------------------------------------------
    # Exit
    # ---------------------------------------------------

    elif choice == 10:

        print("\nProgram Ended Successfully")

    else:

        print("\nInvalid Choice")