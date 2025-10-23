import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, r2_score
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
import os
import re

path = "."

try:
    df_train = pd.read_csv(os.path.join(path, "train_data.txt"), sep=":::", header=None, engine="python")
    df_train.columns = ['SN', 'movie_name', 'category', 'confession']
except FileNotFoundError:
    print(f"Error: Could not find 'train_data.txt' in the script's directory.")
    print("Please make sure 'train_data.txt' is in the same folder as 'movie.py'.")
    exit()
except Exception as e:
    print(f"An error occurred reading the file: {e}")
    exit()

print("--- Training Data Info ---")
print(df_train.head())
print(df_train.info())
print("\nNull values check:")
print(df_train.isnull().sum())

df_train['category'] = df_train['category'].str.strip()

plt.figure(figsize=(14, 10))
count1 = df_train.category.value_counts()
sns.barplot(x=count1, y=count1.index, orient='h')
plt.xlabel('Count', fontsize=18, fontweight='bold')
plt.ylabel('Categories', fontsize=18, fontweight='bold')
plt.title('Movie Genre Plot', fontsize=26, fontweight='bold', color='blue')
plt.xticks(rotation=90, fontsize=13, fontweight='bold', color='green')
plt.yticks(fontsize=13, fontweight='bold', color='green')
plt.show()

def clean_text(text):
    text = text.lower()  
    text = re.sub(r'<.*?>', '', text)  
    text = re.sub(r'[^a-zA-Z\s]', '', text)  
    text = re.sub(r'\s+', ' ', text).strip()  
    return text

print("\nCleaning text data...")
df_train['confession_clean'] = df_train['confession'].apply(clean_text)

vectorizer = TfidfVectorizer(stop_words='english', max_features=10000)
X = vectorizer.fit_transform(df_train["confession_clean"])

encoder = LabelEncoder()
y = encoder.fit_transform(df_train["category"])

print(f"\nShape of TF-IDF features (X): {X.shape}")
print(f"Shape of encoded labels (y): {y.shape}")
print(f"Number of unique classes: {len(encoder.classes_)}")


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

print("\nTraining Naive Bayes model...")
naive_bayes_model = MultinomialNB(alpha=0.1) 
naive_bayes_model.fit(X_train, y_train)
print("Training complete.")

nb_predictions = naive_bayes_model.predict(X_test)

target_names = encoder.classes_

print("\n--- Naive Bayes Model Evaluation ---")
print("Accuracy: ", accuracy_score(y_test, nb_predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, nb_predictions))

print("\nClassification Report:")
print(classification_report(y_test, nb_predictions, target_names=target_names, zero_division=0))