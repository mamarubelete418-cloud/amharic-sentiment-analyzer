import json
import os
import sys

import joblib
import pandas as pd
from datasets import load_dataset
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.preprocess import normalize_amharic, tokenize_amharic


LOCAL_FEEDBACK_PATH = os.path.join(PROJECT_ROOT, "data", "local_feedback_consented.csv")
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "baseline_tfidf_lr.joblib")


def load_afrisenti_amharic() -> pd.DataFrame:
    dataset = load_dataset("masakhane/afrisenti", "amh")
    frames = []
    for split_name in ("train", "validation"):
        if split_name not in dataset:
            continue
        part = dataset[split_name].to_pandas()
        label_feature = dataset[split_name].features["label"]
        if hasattr(label_feature, "names") and label_feature.names:
            part["label"] = part["label"].apply(lambda index: label_feature.names[index])
        else:
            part["label"] = part["label"].astype(str).str.strip().str.lower()
        frames.append(part[["tweet", "label"]].rename(columns={"tweet": "text"}))
    if not frames:
        raise ValueError("The AfriSenti Amharic dataset has no train or validation split.")
    return pd.concat(frames, ignore_index=True)


def load_local_feedback(local_csv_path: str = LOCAL_FEEDBACK_PATH) -> pd.DataFrame:
    if not os.path.exists(local_csv_path):
        raise FileNotFoundError(
            f"Missing {local_csv_path}. Add consented local rows with text and label columns "
            "to evaluate on a held-out local test set."
        )

    frame = pd.read_csv(local_csv_path)
    if not {"text", "label"}.issubset(frame.columns):
        raise ValueError("Local feedback CSV must contain 'text' and 'label' columns.")
    frame = frame.dropna(subset=["text", "label"]).copy()
    frame["text"] = frame["text"].astype(str)
    frame["label"] = frame["label"].astype(str).str.strip().str.lower()
    frame = frame[frame["label"].isin(["positive", "neutral", "negative"])]
    frame["clean_text"] = frame["text"].apply(normalize_amharic)
    return frame.loc[frame["clean_text"].str.len() > 0, ["clean_text", "label"]]


def comment_length_slices(
    y_true: pd.Series,
    y_pred: list[str],
    lengths: pd.Series,
) -> dict[str, dict[str, float | int]]:
    bands = {
        "short (1-10 words)": lengths <= 10,
        "medium (11-25 words)": (lengths > 10) & (lengths <= 25),
        "long (26+ words)": lengths > 25,
    }
    slices = {}
    for name, mask in bands.items():
        if mask.any():
            slices[name] = {
                "count": int(mask.sum()),
                "macro_f1": round(
                    float(f1_score(y_true[mask], pd.Series(y_pred, index=y_true.index)[mask],
                                   average="macro", zero_division=0)),
                    4,
                ),
            }
    return slices


def run_training_and_evaluation() -> None:
    local_frame = load_local_feedback()
    class_counts = local_frame["label"].value_counts()
    if len(local_frame) < 6 or class_counts.min() < 2:
        raise ValueError(
            "The held-out local evaluation needs at least six valid rows "
            "and at least two rows per sentiment class."
        )
    afri_frame = load_afrisenti_amharic()

    local_train, local_test = train_test_split(
        local_frame,
        test_size=0.5,
        stratify=local_frame["label"],
        random_state=42,
    )
    afri_frame["clean_text"] = afri_frame["text"].astype(str).apply(normalize_amharic)
    train_frame = pd.concat(
        [afri_frame[["clean_text", "label"]], local_train],
        ignore_index=True,
    )
    train_frame = train_frame[train_frame["clean_text"].str.len() > 0]

    x_train = train_frame["clean_text"]
    y_train = train_frame["label"]
    x_test = local_test["clean_text"]
    y_test = local_test["label"]

    dummy = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
    dummy_predictions = dummy.predict(x_test)
    dummy_f1 = f1_score(y_test, dummy_predictions, average="macro", zero_division=0)

    tfidf_lr = Pipeline([
        ("tfidf", TfidfVectorizer(
            tokenizer=tokenize_amharic,
            token_pattern=None,
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=20000,
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )),
    ]).fit(x_train, y_train)

    predictions = tfidf_lr.predict(x_test)
    labels = ["negative", "neutral", "positive"]
    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        output_dict=True,
        digits=4,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, predictions, labels=labels).tolist()
    lengths = local_test["clean_text"].str.split().str.len()
    fairness = comment_length_slices(y_test, list(predictions), lengths)

    print(f"Majority Baseline Macro F1: {dummy_f1:.4f}")
    print(f"TF-IDF + LogReg Macro F1  : {report['macro avg']['f1-score']:.4f}")
    print("\nPer-class report:")
    print(classification_report(y_test, predictions, labels=labels, digits=4, zero_division=0))
    print("Confusion matrix (rows=true, columns=predicted; negative, neutral, positive):")
    print(matrix)
    print("Macro F1 by comment length:")
    for band, metrics in fairness.items():
        print(f"  {band}: n={metrics['count']}, macro_f1={metrics['macro_f1']:.4f}")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(tfidf_lr, MODEL_PATH)
    metrics_path = os.path.join(os.path.dirname(MODEL_PATH), "eval_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump({
            "majority_macro_f1": round(float(dummy_f1), 4),
            "tfidf_lr_macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
            "per_class": {
                label: {
                    "precision": round(float(report[label]["precision"]), 4),
                    "recall": round(float(report[label]["recall"]), 4),
                    "f1": round(float(report[label]["f1-score"]), 4),
                    "support": int(report[label]["support"]),
                }
                for label in labels
            },
            "confusion_matrix_labels": labels,
            "confusion_matrix": matrix,
            "comment_length_slices": fairness,
        }, file, indent=2)


if __name__ == "__main__":
    run_training_and_evaluation()
