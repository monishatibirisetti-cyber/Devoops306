import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

print("=" * 50)
print("FAKE NEWS DETECTION - MODEL EVALUATION")
print("=" * 50)

# Load dataset
df = pd.read_csv("processed_fake_news_dataset.csv")

# Input and target
X = df["clean_text"].fillna("")
y = df["label"]

# Same train-test split as Member 3
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nDataset loaded successfully!")
print("Training samples:", len(X_train))
print("Testing samples :", len(X_test))

# TF-IDF
print("\nCreating TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2)
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("TF-IDF completed!")

# Three models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "SVM": LinearSVC(),

    "Random Forest": RandomForestClassifier(
        n_estimators=50,
        random_state=42,
        n_jobs=-1
    )
}

results = []

for name, model in models.items():

    print("\n" + "=" * 50)
    print(name.upper())
    print("=" * 50)

    print("Training", name, "...")

    model.fit(X_train_tfidf, y_train)

    print("Prediction started...")

    y_pred = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"Accuracy : {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall   : {recall * 100:.2f}%")
    print(f"F1 Score : {f1 * 100:.2f}%")

    results.append({
        "Model": name,
        "Accuracy": accuracy * 100,
        "Precision": precision * 100,
        "Recall": recall * 100,
        "F1 Score": f1 * 100
    })

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["REAL", "FAKE"],
        yticklabels=["REAL", "FAKE"]
    )

    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    filename = name.lower().replace(" ", "_") + "_confusion_matrix.png"

    plt.savefig(filename, bbox_inches="tight")

    # IMPORTANT: close graph instead of showing it
    plt.close()

    print("Confusion matrix saved:", filename)


# Model Comparison
results_df = pd.DataFrame(results)

print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))

# Save comparison results
results_df.to_csv("model_comparison.csv", index=False)

print("\nModel comparison saved as model_comparison.csv")


# Best model
best_model = results_df.loc[
    results_df["Accuracy"].idxmax()
]

print("\n" + "=" * 50)
print("BEST PERFORMING MODEL")
print("=" * 50)

print(f"Model: {best_model['Model']}")
print(f"Accuracy: {best_model['Accuracy']:.2f}%")
print(f"Precision: {best_model['Precision']:.2f}%")
print(f"Recall: {best_model['Recall']:.2f}%")
print(f"F1 Score: {best_model['F1 Score']:.2f}%")

print("\nEvaluation completed successfully!")