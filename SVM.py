import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt

# Read the dataset
letter = pd.read_csv("letterdata.csv")
print(letter.shape)

# Print top entries
print(letter.head())

# Input parameters
X = letter.drop('letter', axis=1)

# Output parameters
y = letter['letter']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20)

# Support Vector Classification


# SVM with Linear Kernel
svclassifier = SVC(kernel='linear')

# Train the classifier
svclassifier.fit(X_train, y_train)

# Prediction
y_pred = svclassifier.predict(X_test)


# Print confusion matrix
print(confusion_matrix(y_test, y_pred))

# Print classification report
print(classification_report(y_test, y_pred))

# Accuracy score of the algorithm
print(accuracy_score(y_test, y_pred) * 100)

# ----------- User Input for Prediction -----------

print("\nEnter feature values for prediction:")

#input- 2 4 5 3 2 6 7 8 5 4 3 2 1 6 7 8

# Take input for all features (same number as dataset columns except 'letter')
# Example: if dataset has 16 features, user must enter 16 values

# user_input = list(map(float, input("Enter values separated by space: ").split()))

user_input = [2, 4, 5, 3, 2, 6, 7, 8, 5, 4, 3, 2, 1, 6, 7, 8]

# Convert to numpy array and reshape
user_input = np.array(user_input).reshape(1, -1)

# Predict the class
prediction = svclassifier.predict(user_input)

print("Predicted Letter:", prediction[0])