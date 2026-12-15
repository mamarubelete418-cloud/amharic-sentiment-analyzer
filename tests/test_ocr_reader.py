import unittest
from io import BytesIO
from unittest.mock import patch

from PIL import Image

from src.ocr_reader import extract_amharic_from_image


class OcrReaderTests(unittest.TestCase):
    def make_image(self) -> bytes:
        image = Image.new("RGB", (20, 20), color="white")
        output = BytesIO()
        image.save(output, format="PNG")
        return output.getvalue()

    @patch("src.ocr_reader.pytesseract.get_languages", return_value=["eng"])
    def test_explains_how_to_install_missing_amharic_data(self, _get_languages):
        with self.assertRaisesRegex(RuntimeError, "tesseract-ocr-amh"):
            extract_amharic_from_image(self.make_image())

    @patch("src.ocr_reader.pytesseract.get_languages", return_value=["amh", "eng"])
    @patch("src.ocr_reader.pytesseract.image_to_string", return_value="አቶ ከበደ፣ ደስ ብሎኛል")
    def test_returns_redacted_ocr_text(self, _image_to_string, _get_languages):
        result = extract_amharic_from_image(self.make_image())

        self.assertEqual(result, "[NAME_REDACTED]፣ ደስ ብሎኛል")


if __name__ == "__main__":
    unittest.main()
