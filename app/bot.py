import os
import sys

from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.model import predict_comment, train_or_load_model


model = train_or_load_model()


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "ሰላም! የአማርኛ አስተያየት ይላኩልኝ፤ "
        "ስሜቱን እና የቅሬታ ርዕሱን እነግርዎታለሁ።"
    )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None or update.message.text is None:
        return
    result = predict_comment(update.message.text, model)
    emoji = {
        "positive": "😊",
        "negative": "⚠️",
        "neutral": "➖",
    }.get(result["sentiment"], "ℹ️")
    review_warning = (
        "\n⚠️ Human review recommended (confidence below 55%)."
        if result["confidence"] < 0.55
        else ""
    )
    await update.message.reply_text(
        f"{emoji} Sentiment: {result['sentiment'].upper()} "
        f"({result['confidence'] * 100:.1f}%)\n"
        f"Topic: {result['topic']}\n"
        f"Redacted comment: {result['clean_text']}"
        f"{review_warning}"
    )


if __name__ == "__main__":
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise ValueError("Set TELEGRAM_BOT_TOKEN before starting the bot")

    application = ApplicationBuilder().token(token).build()
    application.add_handler(CommandHandler("start", start))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    application.run_polling()
