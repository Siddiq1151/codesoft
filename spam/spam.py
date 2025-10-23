import pandas as pd
import string
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix

def preprocess_text(text):
    text = text.lower()
    text = "".join([char for char in text if char not in string.punctuation])
    words = text.split()
    
    sw_manual = [
        'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your', 
        'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', 
        'her', 'hers', 'herself', 'it', 'its', 'itself', 'they', 'them', 'their', 
        'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this', 'that', 
        'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 
        'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 
        'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of', 
        'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into', 'through', 
        'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 
        'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then', 
        'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'any', 
        'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 
        'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 
        't', 'can', 'will', 'just', 'don', 'should', 'now'
    ]
    words = [word for word in words if word not in sw_manual]
    
    return " ".join(words)

def load_data():
    try:
        df = pd.read_csv('spam.csv', encoding='latin1')
    except FileNotFoundError:
        print("Error: 'spam.csv' not found.")
        print("Please make sure the file is in the same directory as the script.")
        exit()
        
    df.drop(columns=df.columns[2:], inplace=True, errors='ignore')
    df.rename(columns={'v1': 'label', 'v2': 'message'}, inplace=True)
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    return df

def create_features(df):
    df['transformed_message'] = df['message'].apply(preprocess_text)
    print("Data preparation complete.\n")

    tfidf = TfidfVectorizer(max_features=3000)

    X = tfidf.fit_transform(df['transformed_message']).toarray()
    y = df['label'].values
    
    return X, y, tfidf

def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = MultinomialNB()
    model.fit(X_train, y_train)
    print("Model training complete.\n")
    
    return model, X_test, y_test

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    
    print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Spam']))

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Legitimate', 'Spam'], yticklabels=['Legitimate', 'Spam'])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Model Performance')
    plt.show()

def main():
    df = load_data()
    
    X, y, tfidf = create_features(df)
    
    model, X_test, y_test = train_model(X, y)
    
    evaluate_model(model, X_test, y_test)
    
    print("\n--- Live Spam Tester ---")
    while True:
        user_message = input("Please enter a message (or type 'exit' to quit): ")
        
        if user_message.lower() == 'exit':
            break
            
        processed_message = preprocess_text(user_message)

        vectorized_message = tfidf.transform([processed_message])

        prediction = model.predict(vectorized_message)[0]

        if prediction == 1:
            print(">>> Result: SPAM message. ")
        else:
            print(">>> Result: HAM message. ")

if __name__ == "__main__":
    main()