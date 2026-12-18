import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


print("=" * 60)
print("FAKE NEWS DETECTION - MODEL TRAINING")
print("=" * 60)


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("\n[1/6] Loading dataset...")

df = pd.read_csv(
    "processed_fake_news_dataset.csv",
    usecols=["clean_text", "label"]
)

print("Dataset shape:", df.shape)


# ============================================================
# 2. CLEAN DATA
# ============================================================

df["clean_text"] = df["clean_text"].fillna("").astype(str)

df = df[df["clean_text"].str.strip() != ""]

print("After removing empty text:", df.shape)


# ============================================================
# 3. CHECK LABELS
# ============================================================

print("\n[2/6] Checking labels...")

print(df["label"].value_counts())

print("\nLABEL MAPPING:")
print("0 = REAL")
print("1 = FAKE")


# ============================================================
# 4. TRAIN TEST SPLIT
# ============================================================

print("\n[3/6] Splitting dataset...")

X = df["clean_text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================================
# 5. TF-IDF
# ============================================================

print("\n[4/6] Creating TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 1),
    sublinear_tf=True,
    min_df=2,
    max_df=0.95
)

X_train_tfidf = vectorizer.fit_transform(X_train)

X_test_tfidf = vectorizer.transform(X_test)

print("TF-IDF training shape:", X_train_tfidf.shape)
print("TF-IDF testing shape:", X_test_tfidf.shape)


# ============================================================
# 6. TRAIN SVM
# ============================================================

print("\n[5/6] Training SVM...")

model = LinearSVC(
    C=1.0,
    class_weight="balanced",
    random_state=42
)

model.fit(
    X_train_tfidf,
    y_train
)


# ============================================================
# 7. EVALUATE
# ============================================================

print("\n[6/6] Evaluating model...")

predictions = model.predict(X_test_tfidf)

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(f"\nAccuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        target_names=["REAL", "FAKE"]
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        predictions
    )
)


# ============================================================
# 8. SAVE MODEL
# ============================================================

print("\nSaving model...")

joblib.dump(
    model,
    "svm_fake_news_model.pkl"
)

joblib.dump(
    vectorizer,
    "tfidf_vectorizer.pkl"
)

print("\nModel saved successfully!")

print("\nFiles:")
print("svm_fake_news_model.pkl")
print("tfidf_vectorizer.pkl")

print("\nTraining completed successfully!")