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
# Text Analytics using NLTK
# ---------------------------------------------------

import nltk
import re

from nltk.tokenize import sent_tokenize
from nltk.tokenize import word_tokenize

from nltk.corpus import stopwords

from nltk.stem import PorterStemmer
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer

# ---------------------------------------------------
# Download Required Packages
# ---------------------------------------------------

nltk.download('punkt')

nltk.download('punkt_tab')

nltk.download('stopwords')

nltk.download('wordnet')

nltk.download('averaged_perceptron_tagger')

# NEW PACKAGE FOR POS TAGGING
nltk.download('averaged_perceptron_tagger_eng')

# ---------------------------------------------------
# Sample Text Document
# ---------------------------------------------------

text = """
Tokenization is the first step in text analytics.
The process of breaking down text paragraphs into
smaller chunks such as words or sentences is called
tokenization. Text analytics is very useful in
Natural Language Processing.
"""

# ---------------------------------------------------
# Menu Driven Program
# ---------------------------------------------------

choice = 1

while(choice != 10):

    print("\n------------- MENU -------------")

    print("1. Sentence Tokenization")

    print("2. Word Tokenization")

    print("3. Display Stop Words")

    print("4. Remove Non-Alphabetic Characters")

    print("5. Stemming")

    print("6. Lemmatization")

    print("7. POS Tagging")

    print("8. Remove Stop Words from Text")

    print("9. TF-IDF Representation")

    print("10. Exit")

    choice = int(input("Enter your choice: "))

    # ---------------------------------------------------
    # Sentence Tokenization
    # ---------------------------------------------------

    if choice == 1:

        tokenized_text = sent_tokenize(text)

        print("\nSentence Tokenization:\n")

        print(tokenized_text)

    # ---------------------------------------------------
    # Word Tokenization
    # ---------------------------------------------------

    elif choice == 2:

        tokenized_words = word_tokenize(text)

        print("\nWord Tokenization:\n")

        print(tokenized_words)

    # ---------------------------------------------------
    # Display Stop Words
    # ---------------------------------------------------

    elif choice == 3:

        stop_words = set(stopwords.words("english"))

        print("\nStop Words:\n")

        print(stop_words)

    # ---------------------------------------------------
    # Remove Non-Alphabetic Characters
    # ---------------------------------------------------

    elif choice == 4:

        cleaned_text = re.sub('[^a-zA-Z]', ' ', text)

        print("\nText after removing non-alphabetic characters:\n")

        print(cleaned_text)

    # ---------------------------------------------------
    # Stemming
    # ---------------------------------------------------

    elif choice == 5:

        words = [
            "wait",
            "waiting",
            "waited",
            "waits",
            "learning"
        ]

        ps = PorterStemmer()

        print("\nStemming:\n")

        for w in words:

            print(w, "->", ps.stem(w))

    # ---------------------------------------------------
    # Lemmatization
    # ---------------------------------------------------

    elif choice == 6:

        lemmatizer = WordNetLemmatizer()

        text2 = "studies studying cries cry"

        print("\nLemmatization:\n")

        for w in word_tokenize(text2):

            print(
                w,
                "->",
                lemmatizer.lemmatize(w)
            )

    # ---------------------------------------------------
    # POS Tagging
    # ---------------------------------------------------

    elif choice == 7:

        data = "The pink sweater fit her perfectly"

        words = word_tokenize(data)

        print("\nPOS Tagging:\n")

        print(nltk.pos_tag(words))

    # ---------------------------------------------------
    # Remove Stop Words
    # ---------------------------------------------------

    elif choice == 8:

        stop_words = set(stopwords.words("english"))

        tokens = word_tokenize(text.lower())

        filtered_words = []

        for word in tokens:

            if word not in stop_words:

                filtered_words.append(word)

        print("\nOriginal Tokens:\n")

        print(tokens)

        print("\nFiltered Tokens:\n")

        print(filtered_words)

    # ---------------------------------------------------
    # TF-IDF Representation
    # ---------------------------------------------------

    elif choice == 9:

        documents = [
            "Text analytics is useful",
            "Text mining and text analytics",
            "Natural language processing uses text analytics"
        ]

        vectorizer = TfidfVectorizer()

        tfidf_matrix = vectorizer.fit_transform(documents)

        print("\nTF-IDF Feature Names:\n")

        print(vectorizer.get_feature_names_out())

        print("\nTF-IDF Matrix:\n")

        print(tfidf_matrix.toarray())

    # ---------------------------------------------------
    # Exit
    # ---------------------------------------------------

    elif choice == 10:

        print("\nProgram Ended Successfully")

    else:

        print("\nInvalid Choice")