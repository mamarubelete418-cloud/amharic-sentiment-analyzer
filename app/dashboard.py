import hashlib
import os
import sys
from io import BytesIO

import pandas as pd
import streamlit as st

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.model import predict_comment, train_or_load_model
from src.ocr_reader import extract_amharic_from_image
from src.preprocess import scrub_pii


st.set_page_config(
    page_title="Amharic Feedback Analyzer",
    page_icon="📊",
    layout="wide",
)

st.html(
    """
    <script>
    const appDocument = window.parent.document;
    const appRoot = new URL("/", window.parent.location.href);
    const manifestHref = new URL("app/static/manifest.json", appRoot).href;
    let manifest = appDocument.querySelector('link[rel="manifest"]');
    if (!manifest) {
      manifest = appDocument.createElement("link");
      manifest.rel = "manifest";
      appDocument.head.appendChild(manifest);
    }
    manifest.href = manifestHref;
    let appleIcon = appDocument.querySelector('link[rel="apple-touch-icon"]');
    if (!appleIcon) {
      appleIcon = appDocument.createElement("link");
      appleIcon.rel = "apple-touch-icon";
      appDocument.head.appendChild(appleIcon);
    }
    appleIcon.href = new URL("app/static/icon-192.png", appRoot).href;
    const setMeta = (name, content) => {
      let tag = appDocument.querySelector(`meta[name="${name}"]`);
      if (!tag) {
        tag = appDocument.createElement("meta");
        tag.name = name;
        appDocument.head.appendChild(tag);
      }
      tag.content = content;
    };
    setMeta("viewport", "width=device-width, initial-scale=1");
    setMeta("theme-color", "#123b5d");
    setMeta("apple-mobile-web-app-capable", "yes");
    </script>
    """,
    unsafe_allow_javascript=True,
)


@st.cache_resource
def get_model():
    return train_or_load_model()


@st.cache_data(show_spinner=False)
def extract_cached_ocr(image_bytes: bytes) -> str:
    return extract_amharic_from_image(BytesIO(image_bytes))


model = get_model()
st.title("📊 የደንበኞች አስተያየት መተንተኛ")
st.caption(
    "Comments are redacted before analysis and report display. "
    "Low-confidence predictions need human review."
)


def show_prediction(text: str, button_label: str, key: str) -> None:
    if st.button(button_label, key=key):
        if not text.strip():
            st.warning("Enter a comment first.")
            return
        result = predict_comment(text, model)
        st.json(result)
        if result["confidence"] < 0.55:
            st.warning("Human review recommended: confidence is below 55%.")


paste_tab, scan_tab, batch_tab = st.tabs([
    "Paste / Type Comment",
    "Camera / Photo Scan",
    "Batch Upload & Manager Dashboard",
])

with paste_tab:
    examples = {
        "Positive example": "አገልግሎቱ በጣም ፈጣን ነው አመሰግናለሁ",
        "Negative example": "ረጅም ሰልፍ አለ ከጠዋት ጀምሮ እየጠበቅን ነው",
        "Neutral example": "ቢሮው ነገ ክፍት ነው?",
    }
    selected_example = st.selectbox("Load an example", list(examples))
    if st.button("Use selected example", key="use_example"):
        st.session_state["paste_comment"] = examples[selected_example]

    comment = st.text_area(
        "Enter or paste an Amharic comment",
        key="paste_comment",
        height=160,
    )
    st.caption("PII-redacted preview")
    st.code(scrub_pii(comment) or "(empty)")
    show_prediction(comment, "Analyze comment", "analyze_paste")

with scan_tab:
    st.write("Take a photo of a printed or handwritten feedback form, or upload an image.")
    camera_image = st.camera_input("Take a photo")
    uploaded_image = st.file_uploader(
        "Or choose a photo",
        type=["png", "jpg", "jpeg"],
        key="ocr_image",
    )
    image = camera_image or uploaded_image
    if image is not None:
        image_bytes = image.getvalue()
        try:
            extracted_text = extract_cached_ocr(image_bytes)
        except (RuntimeError, ValueError) as exc:
            st.error(str(exc))
        else:
            st.caption("Edit the extracted, PII-redacted text before analysis")
            text_key = f"ocr_comment_{hashlib.sha256(image_bytes).hexdigest()[:16]}"
            scanned_comment = st.text_area(
                "Extracted comment",
                value=extracted_text,
                key=text_key,
                height=160,
            )
            st.code(scrub_pii(scanned_comment) or "(empty)")
            show_prediction(scanned_comment, "Analyze scanned comment", "analyze_scan")

with batch_tab:
    uploaded_file = st.file_uploader(
        "Upload a CSV or Excel file with a 'text' column",
        type=["csv", "xlsx", "xls"],
        key="batch_file",
    )
    if uploaded_file is None:
        st.info("Upload a file to see sentiment totals, complaint topics, and an anonymized report.")
    else:
        try:
            if uploaded_file.name.lower().endswith(".csv"):
                feedback = pd.read_csv(uploaded_file)
            else:
                feedback = pd.read_excel(uploaded_file)
        except ImportError:
            st.error("Excel support is missing. Install the openpyxl package and restart the app.")
            feedback = None
        except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as exc:
            st.error(f"Could not read the uploaded file: {exc}")
            feedback = None

        if feedback is not None:
            if "text" not in feedback.columns:
                st.error("The uploaded file must include a column named 'text'.")
            elif feedback.empty:
                st.warning("The uploaded file has no rows to analyze.")
            else:
                results = pd.DataFrame([
                    predict_comment(str(text) if pd.notna(text) else "", model)
                    for text in feedback["text"]
                ])
                results = results.rename(columns={"clean_text": "feedback"})
                if "date" in feedback.columns:
                    results["date"] = pd.to_datetime(feedback["date"], errors="coerce")
                results["human_review"] = results["confidence"] < 0.55
                urgent_terms = (
                    "urgent", "emergency", "immediate", "danger",
                    "አስቸኳይ", "ድንገተኛ", "አደጋ", "አስጊ",
                )
                results["potential_urgent_alert"] = results.apply(
                    lambda row: row["sentiment"] == "negative"
                    and any(term in row["feedback"].lower() for term in urgent_terms),
                    axis=1,
                )

                first, second, third, fourth, fifth = st.columns(5)
                first.metric("Total", len(results))
                second.metric("Positive", int((results["sentiment"] == "positive").sum()))
                third.metric("Negative", int((results["sentiment"] == "negative").sum()))
                fourth.metric("Neutral", int((results["sentiment"] == "neutral").sum()))
                fifth.metric("Needs human review", int(results["human_review"].sum()))

                chart_col, topic_col = st.columns(2)
                with chart_col:
                    st.subheader("Sentiment totals")
                    st.bar_chart(results["sentiment"].value_counts())
                with topic_col:
                    st.subheader("Negative complaint topics")
                    topics = results.loc[
                        results["sentiment"] == "negative", "topic"
                    ].value_counts()
                    if topics.empty:
                        st.info("No negative comments were found.")
                    else:
                        st.bar_chart(topics)

                st.subheader("Sentiment trend")
                if "date" in results and results["date"].notna().any():
                    trend = (
                        results.dropna(subset=["date"])
                        .groupby([results["date"].dt.date, "sentiment"])
                        .size()
                        .unstack(fill_value=0)
                    )
                    st.line_chart(trend)
                else:
                    st.info("Add a 'date' column to the upload to view sentiment trends.")

                st.subheader("Comments for manager review")
                urgent_only = st.checkbox("Show potential urgent alerts only")
                review_only = st.checkbox("Show low-confidence predictions only")
                visible = results
                if urgent_only:
                    visible = visible[visible["potential_urgent_alert"]]
                    st.caption(
                        "Alerts are keyword-based and are not a substitute for human review."
                    )
                if review_only:
                    visible = visible[visible["human_review"]]
                st.dataframe(visible, use_container_width=True, hide_index=True)

                report_columns = [
                    "feedback", "sentiment", "confidence", "topic",
                    "human_review", "potential_urgent_alert",
                ]
                if "date" in results:
                    report_columns.insert(0, "date")
                report = results[report_columns]
                st.download_button(
                    "Download anonymized action report (CSV)",
                    data=report.to_csv(index=False).encode("utf-8-sig"),
                    file_name="amharic_feedback_action_report.csv",
                    mime="text/csv",
                )
