import pandas as pd
import numpy as np
import zipfile
import urllib.request
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt
import seaborn as sns


# 1. LOAD AND EXPLORE DATASET

url = "https://github.com/MWiechmann/enron_spam_data/raw/master/enron_spam_data.zip"

if not os.path.exists("enron_spam_data.zip"):
    urllib.request.urlretrieve(url, "enron_spam_data.zip")

with zipfile.ZipFile("enron_spam_data.zip", "r") as zip_ref:
    zip_ref.extractall("email_dataset")

import glob

csv_files = glob.glob("email_dataset/**/*.csv", recursive=True)

if not csv_files:
    raise FileNotFoundError("CSV file not found in the downloaded dataset.")

df = pd.read_csv(csv_files[0], encoding="latin-1")

print("First Five Records:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nClass Distribution:")
print(df["Spam/Ham"].value_counts())


# 2. DATA PREPROCESSING AND BAG OF WORDS

df["Subject"] = df["Subject"].fillna("")
df["Message"] = df["Message"].fillna("")

df["email"] = df["Subject"] + " " + df["Message"]

df = df.drop_duplicates(subset=["email"])

df = df[df["email"].str.strip() != ""]

df["label"] = df["Spam/Ham"].str.lower().str.strip()

df = df[df["label"].isin(["spam", "ham"])]

X = df["email"]
y = df["label"]

print("\nCleaned Dataset Shape:")
print(df.shape)

print("\nWord Count Representation:")


# 3. TRAIN-TEST SPLIT AND MULTINOMIAL NAIVE BAYES

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

vectorizer = CountVectorizer(
    stop_words="english",
    max_features=30000,
    min_df=2,
    ngram_range=(1, 2)
)

X_train_vector = vectorizer.fit_transform(X_train)

X_test_vector = vectorizer.transform(X_test)

print("Training Features:", X_train_vector.shape)
print("Testing Features:", X_test_vector.shape)

model = MultinomialNB(alpha=1.0)

model.fit(X_train_vector, y_train)


# 4. CLASSIFY EMAILS AS SPAM OR NOT SPAM

y_pred = model.predict(X_test_vector)

print("\nPredicted Email Categories:")
print(y_pred[:10])


# 5. TEST MODEL USING NEW EMAIL MESSAGES

new_emails = [
    "Congratulations! You have won a free lottery prize. Claim now!",
    "Dear team, please attend the project meeting tomorrow.",
    "Earn thousands of dollars from home. Click here to register.",
    "Please find attached the monthly financial report.",
    "You have been selected for a special cash reward.",
    "Can we schedule a discussion regarding the project?"
]

new_features = vectorizer.transform(new_emails)

new_predictions = model.predict(new_features)

print("\nNEW EMAIL CLASSIFICATION:")

for email, prediction in zip(new_emails, new_predictions):
    print("\nEmail:", email)
    print("Prediction:", prediction.upper())


# 6. MODEL EVALUATION

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["spam", "ham"]
)

print("\nConfusion Matrix:")
print(cm)


# VISUALIZE CONFUSION MATRIX

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Spam", "Not Spam"],
    yticklabels=["Spam", "Not Spam"]
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Email Spam Classification Confusion Matrix")

plt.show()