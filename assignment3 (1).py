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
import numpy as np

# -------------------------------------------------
# Load Employee Dataset
# -------------------------------------------------

df = pd.read_csv("Employee.csv")
print("Employee Salary Dataset Loaded Successfully")

# -------------------------------------------------
# Load Iris Dataset
# -------------------------------------------------

df2 = pd.read_csv("Iris.csv")
print("Iris Dataset Loaded Successfully")

choice = 1

while(choice != 9):

    print('\n-------------- MENU -----------')
    print('1. Display Employee Dataset Information')
    print('2. Statistical Information of Employee Dataset')
    print('3. Groupwise Statistical Summary of Employee Dataset')
    print('4. Bar Plot for Employee Dataset')
    print('5. Display Iris Dataset Information')
    print('6. Statistical Information of Iris Dataset')
    print('7. Groupwise Statistical Summary of Iris Dataset')
    print('8. Bar Plot for Iris Dataset')
    print('9. Exit')

    choice = int(input("Enter your choice: "))

    # -------------------------------------------------
    # Choice 1 : Employee Dataset Information
    # -------------------------------------------------

    if choice == 1:

        print("\nEmployee Dataset Information:\n")

        print(df.info())

        print("\nShape of Dataset:")
        print(df.shape)

        print("\nColumn Names:")
        print(df.columns)

        print("\nTotal Elements:")
        print(df.size)

        print("\nData Types:")
        print(df.dtypes)

        print("\nFirst 5 Rows:")
        print(df.head())

        print("\nLast 5 Rows:")
        print(df.tail())

        print("\nRandom 5 Rows:")
        print(df.sample(5))

    # -------------------------------------------------
    # Choice 2 : Employee Statistical Information
    # -------------------------------------------------

    elif choice == 2:

        print("\nStatistical Information:\n")

        print(df.describe())

    # -------------------------------------------------
    # Choice 3 : Groupwise Statistics
    # -------------------------------------------------

    elif choice == 3:

        print("\nGroupwise Statistical Summary\n")

        columns = [
            'ExperienceInCurrentDomain',
            'Age',
            'JoiningYear'
        ]

        for column in columns:

            print("\n-------------", column, "-------------\n")

            print(df.groupby('Gender')[column].describe())

    # -------------------------------------------------
    # Choice 4 : Employee Dataset Bar Plot
    # -------------------------------------------------

    elif choice == 4:

        features = [
            'JoiningYear',
            'Age',
            'ExperienceInCurrentDomain'
        ]

        for var in features:

            # Groupwise statistics
            df_stat = df.groupby('Gender')[var].describe()

            # Select required statistics
            df_stat = df_stat[['min', 'max', 'mean', '50%', 'std']]

            # Rename columns
            df_stat.columns = ['Min', 'Max', 'Mean', 'Median', 'STD']

            # Transpose for proper graph
            df_stat = df_stat.T

            # Plot graph
            df_stat.plot(kind='bar', figsize=(10, 6))

            plt.xlabel('Statistical Measures')

            plt.ylabel(var)

            plt.title(f'Employee Dataset Statistics of {var}')

            plt.legend(title='Gender')

            plt.grid(True)

            plt.show()

    # -------------------------------------------------
    # Choice 5 : Iris Dataset Information
    # -------------------------------------------------

    elif choice == 5:

        print("\nIris Dataset Information:\n")

        print(df2.info())

        print("\nShape of Dataset:")
        print(df2.shape)

        print("\nColumn Names:")
        print(df2.columns)

        print("\nTotal Elements:")
        print(df2.size)

        print("\nData Types:")
        print(df2.dtypes)

        print("\nFirst 5 Rows:")
        print(df2.head())

        print("\nLast 5 Rows:")
        print(df2.tail())

        print("\nRandom 5 Rows:")
        print(df2.sample(5))

    # -------------------------------------------------
    # Choice 6 : Iris Statistical Information
    # -------------------------------------------------

    elif choice == 6:

        print("\nStatistical Information of Iris Dataset:\n")

        print(df2.describe())

    # -------------------------------------------------
    # Choice 7 : Iris Groupwise Statistics
    # -------------------------------------------------

    elif choice == 7:

        print("\nGroupwise Statistical Summary\n")

        columns = [
            'SepalLengthCm',
            'SepalWidthCm',
            'PetalLengthCm',
            'PetalWidthCm'
        ]

        for column in columns:

            print("\n-------------", column, "-------------\n")

            print(df2.groupby('Species')[column].describe())

    # -------------------------------------------------
    # Choice 8 : Iris Bar Plot
    # -------------------------------------------------

    elif choice == 8:

        features = [
            'SepalLengthCm',
            'SepalWidthCm',
            'PetalLengthCm',
            'PetalWidthCm'
        ]

        for var in features:

            grouped_stats = df2.groupby('Species')[var].agg(
                ['min', 'max', 'mean', 'median', 'std']
            )

            # Rename columns
            grouped_stats.columns = [
                'Min',
                'Max',
                'Mean',
                'Median',
                'STD'
            ]

            # Transpose graph
            grouped_stats = grouped_stats.T

            # Plot
            grouped_stats.plot(kind='bar', figsize=(10, 6))

            plt.xlabel('Statistical Measures')

            plt.ylabel(var)

            plt.title(f'Iris Dataset Statistics of {var}')

            plt.legend(title='Species')

            plt.grid(True)

            plt.show()

    # -------------------------------------------------
    # Exit
    # -------------------------------------------------

    elif choice == 9:

        print("\nProgram Ended Successfully")

    else:

        print("\nInvalid Choice")