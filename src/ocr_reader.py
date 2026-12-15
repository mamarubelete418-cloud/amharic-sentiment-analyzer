from io import BytesIO
from typing import BinaryIO

import pytesseract
from PIL import Image, ImageOps, UnidentifiedImageError
from pytesseract import TesseractError
from pytesseract.pytesseract import TesseractNotFoundError

from src.preprocess import scrub_pii


def extract_amharic_from_image(image_file: BinaryIO | bytes) -> str:
    source = BytesIO(image_file) if isinstance(image_file, bytes) else image_file
    try:
        image = Image.open(source)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("This image could not be read. Upload a PNG or JPEG photo.") from exc

    try:
        languages = pytesseract.get_languages(config="")
    except TesseractNotFoundError as exc:
        raise RuntimeError(
            "Tesseract OCR is not installed. Install tesseract-ocr and tesseract-ocr-amh, "
            "then restart the app."
        ) from exc
    if "amh" not in languages:
        raise RuntimeError(
            "Amharic OCR data is missing. Install tesseract-ocr-amh "
            "(on Ubuntu: sudo apt-get install tesseract-ocr tesseract-ocr-amh), "
            "then restart the app."
        )

    grayscale = ImageOps.autocontrast(ImageOps.grayscale(image))
    thresholded = grayscale.point(lambda pixel: 255 if pixel > 160 else 0)
    try:
        extracted = pytesseract.image_to_string(thresholded, lang="amh+eng", config="--psm 6")
    except TesseractNotFoundError as exc:
        raise RuntimeError("Tesseract OCR is not installed or is not on PATH.") from exc
    except TesseractError as exc:
        raise RuntimeError(f"Tesseract could not read this image: {exc}") from exc
    return scrub_pii(extracted).strip()
