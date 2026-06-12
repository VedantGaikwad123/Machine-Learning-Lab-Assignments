
# Naive Bayes Classifier for Email Spam Detection

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# -------------------------------
# Step 1: Load Dataset
# -------------------------------
# Sample dataset (you can replace with CSV file)
data = {
    'message': [
        'Win money now', 
        'Limited offer just for you',
        'Hello friend how are you',
        'Let us meet tomorrow',
        'Claim your prize now',
        'Important update about your account',
        'Congratulations you won lottery',
        'Can we schedule a meeting'
    ],
    'label': [
        'spam', 'spam', 'ham', 'ham',
        'spam', 'ham', 'spam', 'ham'
    ]
}

df = pd.DataFrame(data)

print("Dataset:\n", df.head())

# -------------------------------
# Step 2: Split Data
# -------------------------------
X = df['message']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)

# -------------------------------
# Step 3: Convert Text to Numbers
# -------------------------------
vectorizer = CountVectorizer()

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -------------------------------
# Step 4: Train Naive Bayes Model
# -------------------------------
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# -------------------------------
# Step 5: Prediction
# -------------------------------
y_pred = model.predict(X_test_vec)

# -------------------------------
# Step 6: Evaluation
# -------------------------------
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nAccuracy:", accuracy_score(y_test, y_pred) * 100)

# -------------------------------
# Step 7: User Input Prediction
# -------------------------------
print("\n--- Spam Detection ---")
user_input = input("Enter an email message: ")

user_vec = vectorizer.transform([user_input])
prediction = model.predict(user_vec)

print("Prediction:", prediction[0])