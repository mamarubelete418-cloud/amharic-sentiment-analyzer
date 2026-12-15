---
title: Amharic Customer Feedback Analyzer
sdk: streamlit
app_file: app/dashboard.py
---

# Amharic Customer-Feedback Sentiment Analyzer

A decision-support demo for analyzing Amharic feedback through a dashboard, image OCR, spreadsheets, or a Telegram bot. Predictions are not a substitute for a manager's review.

## Run on your computer

Install Python 3.10 or newer. From the project folder, create an environment and install the Python packages:

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app/dashboard.py
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/dashboard.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`. For camera OCR, install Tesseract and its Amharic language data first:

```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-amh
```

On Windows or macOS, install Tesseract and make sure its Amharic (`amh`) language data is available. The OCR tab also accepts uploaded PNG and JPEG images.

## Use on a phone or install on a device

The dashboard is a web app, not an Android APK. To open it on a phone while both devices are on the same Wi-Fi, start Streamlit with:

```bash
streamlit run app/dashboard.py --server.address 0.0.0.0
```

Use the PC's local IP address and port `8501` in the phone's browser. For example: `http://192.168.1.25:8501`. Allow the connection through the PC firewall if asked.

When the dashboard is served over HTTPS, supported browsers can offer **Install app** or **Add to Home Screen**. On iPhone, use Safari's **Share → Add to Home Screen**. The app needs its Streamlit server to stay online; it does not provide offline analysis.

## GitHub Codespaces and Hugging Face Spaces

In Codespaces, run `streamlit run app/dashboard.py` and open forwarded port `8501` in the Ports panel. For Hugging Face Spaces, this repository includes Streamlit app metadata, Python dependencies in `requirements.txt`, and Tesseract packages in `packages.txt`.

## Publish the dashboard

The easiest hosted option is Streamlit Community Cloud:

1. Push the project source to your GitHub repository. Do not push local feedback files, model files, or secrets; `.gitignore` excludes these.
2. Sign in to Streamlit Community Cloud with GitHub and create a new app.
3. Select this repository and branch, and set the app file to `app/dashboard.py`.
4. Deploy. Save the HTTPS app URL to open it again later or install it from a supported browser.

The hosted dashboard needs an active internet connection. Free hosting may pause an app when it is idle, so the first visit later may take a little time to start. The Telegram bot is a separate process and needs a host that can keep it running; do not run it by putting its token in the dashboard.

## Train and evaluate the model

The dashboard can create a small built-in demo model if no saved model exists. For held-out evaluation, add consented local data to `data/local_feedback_consented.csv` with `text` and `label` columns. Labels must be `positive`, `neutral`, or `negative`; include at least two valid rows for each class. Then run:

```bash
python src/train_eval.py
```

The script uses AfriSenti Amharic training data and a stratified held-out local test set. It reports macro F1, per-class scores, a confusion matrix, and comment-length slices; the model and metrics are saved under `models/`. Internet access is needed to download AfriSenti.

## Telegram bot

Create a bot with [@BotFather](https://t.me/BotFather), copy its token, and run the bot on a computer or server that stays online:

**Windows PowerShell**

```powershell
$env:TELEGRAM_BOT_TOKEN="your-token"
.\.venv\Scripts\python.exe app/bot.py
```

**Linux / macOS**

```bash
export TELEGRAM_BOT_TOKEN="your-token"
python app/bot.py
```

Open the bot in Telegram on your phone and press **Start**. Do not commit the bot token or send real personal data to an untrusted deployment.

## Privacy and limitations

Phone numbers, email addresses, long numeric IDs, and names following common Amharic honorifics are redacted before prediction and report display. Automatic name detection is heuristic and cannot guarantee that all personal information is removed; review data before sharing or storing it. Uploaded files are processed by the running app and are not saved as source files by the dashboard.

Low-confidence predictions (below 55%) are flagged for human review. Potential urgent alerts are keyword-based and require human verification. This project is a prototype, not a legal compliance certification or a production service.
