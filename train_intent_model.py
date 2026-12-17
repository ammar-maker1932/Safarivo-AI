import os
import pickle
import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingRegressor, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, r2_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC


def build_vectorizer():
    return FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(1, 3),
                sublinear_tf=True,
                min_df=1,
            ),
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                lowercase=True,
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=True,
                min_df=1,
            ),
        ),
    ])


def train_intent_classifier():
    data = pd.read_csv("intent_dataset/intent_data.csv")
    data = data.dropna(subset=["text", "intent"])
    data["text"] = data["text"].astype(str).str.strip()
    data["intent"] = data["intent"].astype(str).str.strip()
    data = data[(data["text"] != "") & (data["intent"] != "")]
    data = data.drop_duplicates(subset=["text", "intent"]).reset_index(drop=True)

    X = data["text"]
    y = data["intent"]

    print("\nSAFARIVO AI INTENT MODEL TRAINING")
    print("=================================")
    print(f"\nTotal examples: {len(data)}")
    print("\nExamples per intent:")
    print(y.value_counts())

    if y.value_counts().min() < 5:
        raise ValueError("Every intent needs at least 5 training examples for 5-fold CV.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    candidates = {
        "LogisticRegression(C=4)": Pipeline([
            ("features", build_vectorizer()),
            (
                "classifier",
                LogisticRegression(
                    C=4.0,
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]),
        "CalibratedLinearSVC(C=1.0)": Pipeline([
            ("features", build_vectorizer()),
            (
                "classifier",
                CalibratedClassifierCV(
                    estimator=LinearSVC(C=1.0, class_weight="balanced", random_state=42),
                    cv=3,
                    method="sigmoid",
                ),
            ),
        ]),
        "ComplementNB(alpha=0.3)": Pipeline([
            ("features", build_vectorizer()),
            ("classifier", ComplementNB(alpha=0.3)),
        ]),
        "SoftVotingEnsemble": Pipeline([
            ("features", build_vectorizer()),
            (
                "classifier",
                VotingClassifier(
                    estimators=[
                        (
                            "lr",
                            LogisticRegression(
                                C=4.0,
                                max_iter=3000,
                                class_weight="balanced",
                                random_state=42,
                            ),
                        ),
                        (
                            "svc",
                            CalibratedClassifierCV(
                                estimator=LinearSVC(C=1.0, class_weight="balanced", random_state=42),
                                cv=3,
                                method="sigmoid",
                            ),
                        ),
                        ("nb", ComplementNB(alpha=0.3)),
                    ],
                    voting="soft",
                    weights=[2, 2, 1],
                ),
            ),
        ]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_name = None
    best_cv_score = -1.0
    best_pipeline = None

    print("\nComparing candidate models (5-fold Stratified CV on training split):")
    print("---------------------------------------------------------------------")
    for name, pipeline in candidates.items():
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")
        mean_score = float(scores.mean())
        std_score = float(scores.std())
        print(f"  {name:30s} -> CV accuracy: {mean_score:.2%} (±{std_score:.2%})")
        if mean_score > best_cv_score:
            best_cv_score = mean_score
            best_name = name
            best_pipeline = pipeline

    print(f"\nSelected best model: {best_name}")
    best_pipeline.fit(X_train, y_train)
    predictions = best_pipeline.predict(X_test)
    test_accuracy = accuracy_score(y_test, predictions)

    print(f"Held-out test accuracy: {test_accuracy:.2%}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    # Refit selected architecture on all available examples
    best_pipeline.fit(X, y)

    os.makedirs("assets", exist_ok=True)
    with open("assets/intent_model.pkl", "wb") as file:
        pickle.dump(best_pipeline, file)

    print("Saved intent model -> assets/intent_model.pkl")

    # Sanity check real-world phrases
    smoke_tests = [
        "Assalam o alaikum",
        "I want to visit Hunza",
        "50k",
        "four people",
        "5 days",
        "lakes and photography",
        "leaving from Lahore",
        "show day by day itinerary",
        "how much will hunza cost for 3 people",
        "help me use this",
        "start over",
        "thank you so much",
    ]
    print("\nSmoke predictions with confidence:")
    probs = best_pipeline.predict_proba(smoke_tests)
    classes = best_pipeline.classes_
    for text, prob_row in zip(smoke_tests, probs):
        idx = prob_row.argmax()
        print(f"  {text!r:42s} -> {classes[idx]} ({prob_row[idx]:.1%})")


def train_budget_estimator():
    budget_path = "dataset/travel_budget.csv"
    if not os.path.exists(budget_path):
        print("\nSkipping budget estimator: dataset/travel_budget.csv not found.")
        return

    df = pd.read_csv(budget_path)
    feature_cols = [
        "destination_hunza",
        "destination_skardu",
        "destination_naran",
        "destination_murree",
        "destination_swat",
        "trip_days",
        "travellers",
        "accommodation_budget",
        "accommodation_standard",
        "accommodation_luxury",
    ]
    target_cols = [
        "transport_cost_pkr",
        "accommodation_cost_pkr",
        "food_cost_pkr",
        "other_cost_pkr",
    ]

    X = df[feature_cols]
    y = df[target_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    estimator = MultiOutputRegressor(
        GradientBoostingRegressor(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.08,
            random_state=42,
        )
    )
    estimator.fit(X_train, y_train)

    preds = estimator.predict(X_test)
    pred_totals = preds.sum(axis=1)
    true_totals = y_test.sum(axis=1).values
    r2 = r2_score(true_totals, pred_totals)
    mae = mean_absolute_error(true_totals, pred_totals)

    print("\nSAFARIVO AI BUDGET ESTIMATOR TRAINING")
    print("=====================================")
    print(f"Records: {len(df)} | Total Cost R^2: {r2:.4f} | MAE: {mae:,.0f} PKR")

    estimator.fit(X, y)
    artifact = {
        "model": estimator,
        "feature_cols": feature_cols,
        "target_cols": target_cols,
    }
    with open("assets/budget_estimator.pkl", "wb") as file:
        pickle.dump(artifact, file)

    print("Saved budget estimator -> assets/budget_estimator.pkl")


if __name__ == "__main__":
    train_intent_classifier()
    train_budget_estimator()
