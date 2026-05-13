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



import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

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

    count = df[(df[var] > high) | (df[var] < low)][var].count()

    print("Total outliers:", count)

    # Remove Outliers
    df = df[(df[var] >= low) & (df[var] <= high)]

    print("Outliers removed successfully")

    return df


# ---------------------------------------------------
# Load Dataset
# ---------------------------------------------------

df = pd.read_csv("student_dataset.csv")

print("Student Academic Performance Dataset Loaded Successfully")

# ---------------------------------------------------
# Menu Driven Program
# ---------------------------------------------------

choice = 0

while choice != 9:

    print("\n------------- MENU -------------")
    print("1. Display Dataset Information")
    print("2. Display Statistical Information")
    print("3. Find Missing Values")
    print("4. Detect and Remove Outliers")
    print("5. Convert Categorical to Numerical")
    print("6. Boxplot (gender vs raisedhands)")
    print("7. Boxplot (gender, nationality, discussion)")
    print("8. Scatterplot")
    print("9. Exit")

    choice = int(input("Enter your choice: "))

    # ---------------------------------------------------
    # Choice 1
    # ---------------------------------------------------

    if choice == 1:

        print("\nDataset Information:\n")
        print(df.info())

        print("\nShape of Dataset:")
        print(df.shape)

        print("\nColumn Names:")
        print(df.columns)

        print("\nDataset Size:")
        print(df.size)

        print("\nData Types:")
        print(df.dtypes)

        print("\nFirst 5 Rows:")
        print(df.head())

        print("\nLast 5 Rows:")
        print(df.tail())

        print("\nRandom 5 Rows:")
        print(df.sample(5))

    # ---------------------------------------------------
    # Choice 2
    # ---------------------------------------------------

    elif choice == 2:

        print("\nStatistical Information:\n")
        print(df.describe())

    # ---------------------------------------------------
    # Choice 3
    # ---------------------------------------------------

    elif choice == 3:

        print("\nMissing Values:\n")
        print(df.isnull().sum())

    # ---------------------------------------------------
    # Choice 4
    # ---------------------------------------------------

    elif choice == 4:

        numcolumns = [
            'raisedhands',
            'VisITedResources',
            'AnnouncementsView',
            'Discussion'
        ]

        # Before removing outliers
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))

        fig.suptitle("Before Removing Outliers")

        sns.boxplot(data=df, x='raisedhands', ax=axes[0, 0])
        sns.boxplot(data=df, x='VisITedResources', ax=axes[0, 1])
        sns.boxplot(data=df, x='AnnouncementsView', ax=axes[1, 0])
        sns.boxplot(data=df, x='Discussion', ax=axes[1, 1])

        plt.tight_layout()
        plt.show()

        # Remove Outliers
        print("\nDetecting Outliers...\n")

        for var in numcolumns:
            df = DetectOutlier(df, var)

        # After removing outliers
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))

        fig.suptitle("After Removing Outliers")

        sns.boxplot(data=df, x='raisedhands', ax=axes[0, 0])
        sns.boxplot(data=df, x='VisITedResources', ax=axes[0, 1])
        sns.boxplot(data=df, x='AnnouncementsView', ax=axes[1, 0])
        sns.boxplot(data=df, x='Discussion', ax=axes[1, 1])

        plt.tight_layout()
        plt.show()

    # ---------------------------------------------------
    # Choice 5
    # ---------------------------------------------------

    elif choice == 5:

        print("\nBefore Encoding:")
        print(df['gender'].dtype)

        # Convert categorical to numerical
        df['gender'] = df['gender'].astype('category')

        df['gender'] = df['gender'].cat.codes

        print("\nAfter Encoding:")
        print(df['gender'].dtype)

        print("\nEncoded Values:")
        print(df['gender'].unique())

    # ---------------------------------------------------
    # Choice 6
    # ---------------------------------------------------

    elif choice == 6:

        sns.boxplot(
            data=df,
            x='gender',
            y='raisedhands',
            hue='gender'
        )

        plt.title("Boxplot: Gender vs Raised Hands")

        plt.show()

    # ---------------------------------------------------
    # Choice 7
    # ---------------------------------------------------

    elif choice == 7:

        sns.boxplot(
            data=df,
            x='NationalITy',
            y='Discussion',
            hue='gender'
        )

        plt.title("Boxplot: Gender, Nationality, Discussion")

        plt.xticks(rotation=90)

        plt.show()

    # ---------------------------------------------------
    # Choice 8
    # ---------------------------------------------------

    elif choice == 8:

        sns.scatterplot(
            data=df,
            x='raisedhands',
            y='VisITedResources',
            hue='gender'
        )

        plt.title("Scatterplot")

        plt.show()

    # ---------------------------------------------------
    # Choice 9
    # ---------------------------------------------------

    elif choice == 9:

        print("\nProgram Ended Successfully")

    else:

        print("\nInvalid Choice")