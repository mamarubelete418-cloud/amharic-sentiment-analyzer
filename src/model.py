import os

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocess import normalize_amharic


MODEL_PATH = os.path.join("models", "baseline_tfidf_lr.joblib")

SEED_DATA = [
    ("አገልግሎቱ በጣም ፈጣን እና ጥሩ ነው አመሰግናለሁ", "positive"),
    ("ሰራተኞቹ በትህትና እና በፍጥነት አስተናግደውኛል", "positive"),
    ("በጣም ደስ የሚል መስተንግዶ ነው ያገኘሁት", "positive"),
    ("ረጅም ሰልፍ አለ ማንም የሚያስተናግድ የለም", "negative"),
    ("ሲስተም የለም እያሉ ቀኑን ሙሉ አጉላሉን", "negative"),
    ("ሰራተኛው በጣም ተቆጥቶ ነው ያናገረኝ አገልግሎቱ ደካማ ነው", "negative"),
    ("ክፍያው ተሳስቶብኝ ማስተካከል አልቻልኩም", "negative"),
    ("ቢሮው ዛሬ እስከ ስንት ሰዓት ነው ክፍት የሚሆነው", "neutral"),
    ("መታወቂያ ለማደስ ምን ምን ማሟላት ያስፈልጋል", "neutral"),
    ("ማመልከቻዬን ትላንት አስገብቻለሁ", "neutral"),
]

TOPIC_KEYWORDS = {
    "Long Wait / Queue (ሰልፍ እና መዘግየት)": ["ሰልፍ", "ዘገየ", "መዘግየት", "ሰዓት", "ቀጠሮ", "ተራ", "ቆየን", "አጉላሉን"],
    "System / Network Down (ሲስተም እና ኔትወርክ)": ["ሲስተም", "ኔትወርክ", "መብራት", "ኮምፒውተር", "ተቋርጧል", "አይሰራም"],
    "Staff Attitude (የሰራተኛ መስተንግዶ)": ["ሰራተኛ", "ትህትና", "መስተንግዶ", "ስድብ", "ተቆጥቶ", "ንቀት", "አያያዝ"],
    "Billing / Payment (ክፍያ እና ደረሰኝ)": ["ክፍያ", "ብር", "ደረሰኝ", "ሂሳብ", "ተሳስቶ", "ታክስ", "ቅጣት"],
    "Documents / Bureaucracy (ሰነድ እና ማህተም)": ["ሰነድ", "ማህተም", "ፊርማ", "መታወቂያ", "ፎርም", "ፋይል", "ማመልከቻ"],
}


def train_or_load_model(csv_path: str | None = None) -> Pipeline:
    if os.path.exists(MODEL_PATH) and csv_path is None:
        return joblib.load(MODEL_PATH)

    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        if "text" not in df or "label" not in df:
            raise ValueError("Training CSV must contain 'text' and 'label' columns")
        df = df.dropna(subset=["text", "label"]).copy()
    else:
        df = pd.DataFrame(SEED_DATA, columns=["text", "label"])

    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["label"].isin({"positive", "neutral", "negative"})].copy()
    df["clean_text"] = df["text"].apply(normalize_amharic)
    df = df[df["clean_text"].str.len() > 0]
    if df.empty:
        raise ValueError("No valid training rows remain after preprocessing")
    if df["label"].nunique() < 2:
        raise ValueError("Training data must contain at least two sentiment classes")

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=15000)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    pipeline.fit(df["clean_text"], df["label"])
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    return pipeline


def detect_topic(clean_text: str, sentiment: str) -> str:
    if sentiment != "negative":
        return "N/A (Non-Complaint)"

    best_topic = "General Service Issue (አጠቃላይ ቅሬታ)"
    max_hits = 0
    for topic, keywords in TOPIC_KEYWORDS.items():
        hits = sum(1 for keyword in keywords if normalize_amharic(keyword) in clean_text)
        if hits > max_hits:
            max_hits = hits
            best_topic = topic
    return best_topic


def predict_comment(text: str, model: Pipeline) -> dict:
    clean = normalize_amharic(text)
    if not clean:
        return {"clean_text": "", "sentiment": "neutral", "confidence": 0.0, "topic": "N/A"}

    probabilities = model.predict_proba([clean])[0]
    best_idx = probabilities.argmax()
    sentiment = model.classes_[best_idx]
    confidence = float(probabilities[best_idx])
    return {
        "clean_text": clean,
        "sentiment": sentiment,
        "confidence": round(confidence, 3),
        "topic": detect_topic(clean, sentiment),
    }
