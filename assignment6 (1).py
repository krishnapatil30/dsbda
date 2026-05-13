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
# Data Analytics III
# Naive Bayes using Iris Dataset
# ---------------------------------------------------

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.naive_bayes import GaussianNB
from sklearn.naive_bayes import BernoulliNB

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

    # Remove Outliers
    df = df[(df[var] >= low) &
            (df[var] <= high)]

    print("Outliers removed successfully")

    return df

# ---------------------------------------------------
# Function to Display Confusion Matrix
# ---------------------------------------------------

def Display(y_test, y_pred):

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

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)

    print("\nAccuracy:")

    print(accuracy)

    # Error Rate
    error_rate = 1 - accuracy

    print("\nError Rate:")

    print(error_rate)

    # Precision
    precision = precision_score(
        y_test,
        y_pred,
        average='macro'
    )

    print("\nPrecision:")

    print(precision)

    # Recall
    recall = recall_score(
        y_test,
        y_pred,
        average='macro'
    )

    print("\nRecall:")

    print(recall)

    # Classification Report
    print("\nClassification Report:\n")

    print(classification_report(y_test, y_pred))

# ---------------------------------------------------
# Load Dataset
# ---------------------------------------------------

df = pd.read_csv("Iris.csv")

print("Iris Dataset Loaded Successfully")

# ---------------------------------------------------
# Menu Driven Program
# ---------------------------------------------------

choice = 1

while(choice != 9):

    print("\n------------- MENU -------------")

    print("1. Display Dataset Information")

    print("2. Find Missing Values")

    print("3. Detect and Remove Outliers")

    print("4. Encoding using Label Encoder")

    print("5. Find Correlation Matrix")

    print("6. Apply Bernoulli Naive Bayes")

    print("7. Apply Gaussian Naive Bayes")

    print("8. Prediction on User Input")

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
    # Choice 3 : Outlier Detection
    # ---------------------------------------------------

    elif choice == 3:

        Variety = [
            'SepalLengthCm',
            'SepalWidthCm',
            'PetalLengthCm',
            'PetalWidthCm'
        ]

        # Before removing outliers
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))

        fig.suptitle("Before Removing Outliers")

        sns.boxplot(data=df,
                    x='SepalLengthCm',
                    ax=axes[0, 0])

        sns.boxplot(data=df,
                    x='SepalWidthCm',
                    ax=axes[0, 1])

        sns.boxplot(data=df,
                    x='PetalLengthCm',
                    ax=axes[1, 0])

        sns.boxplot(data=df,
                    x='PetalWidthCm',
                    ax=axes[1, 1])

        plt.tight_layout()

        plt.show()

        # Detect Outliers
        print("\nDetecting Outliers...\n")

        for var in Variety:

            df = DetectOutlier(df, var)

        # After removing outliers
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))

        fig.suptitle("After Removing Outliers")

        sns.boxplot(data=df,
                    x='SepalLengthCm',
                    ax=axes[0, 0])

        sns.boxplot(data=df,
                    x='SepalWidthCm',
                    ax=axes[0, 1])

        sns.boxplot(data=df,
                    x='PetalLengthCm',
                    ax=axes[1, 0])

        sns.boxplot(data=df,
                    x='PetalWidthCm',
                    ax=axes[1, 1])

        plt.tight_layout()

        plt.show()

    # ---------------------------------------------------
    # Choice 4 : Label Encoding
    # ---------------------------------------------------

    elif choice == 4:

        encoder = LabelEncoder()

        df['Species'] = encoder.fit_transform(df['Species'])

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
    # Choice 6 : Bernoulli Naive Bayes
    # ---------------------------------------------------

    elif choice == 6:

        X = df.iloc[:, 1:5].values

        y = df['Species'].values

        # Split Dataset
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=0
        )

        # Standardization
        scaler = StandardScaler()

        X_train = scaler.fit_transform(X_train)

        X_test = scaler.transform(X_test)

        # Bernoulli NB
        classifier = BernoulliNB()

        classifier.fit(X_train, y_train)

        y_pred = classifier.predict(X_test)

        print("\nPredicted Values:\n")

        print(y_pred)

        # Accuracy
        print("\nAccuracy:")

        print(accuracy_score(y_test, y_pred))

        # Display Metrics
        Display(y_test, y_pred)

    # ---------------------------------------------------
    # Choice 7 : Gaussian Naive Bayes
    # ---------------------------------------------------

    elif choice == 7:

        X = df.iloc[:, 1:5].values

        y = df['Species'].values

        # Split Dataset
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=0
        )

        # Standardization
        scaler = StandardScaler()

        X_train = scaler.fit_transform(X_train)

        X_test = scaler.transform(X_test)

        # Gaussian NB
        classifier = GaussianNB()

        classifier.fit(X_train, y_train)

        y_pred = classifier.predict(X_test)

        print("\nPredicted Values:\n")

        print(y_pred)

        # Accuracy
        print("\nAccuracy:")

        print(accuracy_score(y_test, y_pred))

        # Display Metrics
        Display(y_test, y_pred)

    # ---------------------------------------------------
    # Choice 8 : Prediction
    # ---------------------------------------------------

    elif choice == 8:

        sepal_length = float(input("Enter Sepal Length: "))

        sepal_width = float(input("Enter Sepal Width: "))

        petal_length = float(input("Enter Petal Length: "))

        petal_width = float(input("Enter Petal Width: "))

        # Input Data
        features = scaler.transform([[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]])

        prediction = classifier.predict(features)

        print("\nPredicted Species:")

        print(prediction[0])

    # ---------------------------------------------------
    # Exit
    # ---------------------------------------------------

    elif choice == 9:

        print("\nProgram Ended Successfully")

    else:

        print("\nInvalid Choice")