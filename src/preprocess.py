import re


AMHARIC_CHAR_MAP = {
    "ሐ": "ሀ", "ሑ": "ሁ", "ሒ": "ሂ", "ሓ": "ሃ", "ሔ": "ሄ", "ሕ": "ህ", "ሖ": "ሆ",
    "ኀ": "ሀ", "ኁ": "ሁ", "ኂ": "ሂ", "ኃ": "ሃ", "ኄ": "ሄ", "ኅ": "ህ", "ኆ": "ሆ",
    "ኻ": "ሀ",
    "ሠ": "ሰ", "ሡ": "ሱ", "ሢ": "ሲ", "ሣ": "ሳ", "ሤ": "ሴ", "ሥ": "ስ", "ሦ": "ሶ",
    "ዐ": "አ", "ዑ": "ኡ", "ዒ": "ኢ", "ዓ": "ኣ", "ዔ": "ኤ", "ዕ": "እ", "ዖ": "ኦ",
    "ፀ": "ጸ", "ፁ": "ጹ", "ፂ": "ጺ", "ፃ": "ጻ", "ፄ": "ጼ", "ፅ": "ጽ", "ፆ": "ጾ",
}
TRANS_TABLE = str.maketrans(AMHARIC_CHAR_MAP)

AMHARIC_STOPWORDS = {
    "ነው", "ናት", "ናቸው", "ነበር", "እና", "ወይም", "ግን", "ነገር", "ላይ", "ውስጥ",
    "ወደ", "ከ", "ለ", "በ", "የ", "ይህ", "ያ", "እዚህ", "እዚያ", "ሁሉ", "በጣም",
}


def scrub_pii(text: str) -> str:
    if not isinstance(text, str):
        return ""

    phone_pattern = r"(?<!\w)(?:\+?251[\s-]*)?(?:0?[79](?:[\s-]?\d){8})(?!\w)"
    text = re.sub(phone_pattern, "[PHONE_REDACTED]", text)
    text = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[EMAIL_REDACTED]", text)
    honorific_pattern = (
        r"(?:አቶ|ወ/ሮ|ወይዘሮ|ወ/ሪት|ወይዘሪት|ዶ/ር|ኢንጂነር|ሻለቃ|ኮሎኔል|አምባሳደር)"
        r"\s+[\u1200-\u135A]+(?:\s+[\u1200-\u135A]+)?"
    )
    text = re.sub(honorific_pattern, "[NAME_REDACTED]", text)
    text = re.sub(r"(?<!\d)\d{6,}(?!\d)", "[ID_REDACTED]", text)
    return text


def normalize_amharic(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = scrub_pii(text)
    text = text.translate(TRANS_TABLE)
    text = re.sub(r"http\S+|www\.\S+|@\w+", " ", text)
    text = re.sub(r"[\u1360-\u1368\u002E\u002C\u0021\u003F\u003B\u003A\u0022\u0027()\[\]{}\-\/\\]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_amharic(text: str) -> list[str]:
    clean = normalize_amharic(text)
    return [token for token in clean.split() if token not in AMHARIC_STOPWORDS and len(token) > 1]
