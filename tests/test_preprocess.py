import unittest

from src.preprocess import normalize_amharic, scrub_pii


class PreprocessTests(unittest.TestCase):
    def test_scrubs_ethiopian_mobile_numbers_email_ids_and_honorific_names(self):
        comment = (
            "አቶ ከበደ ሙሉጌታ +251 91 234 5678, 0912345678, "
            "071 234 5678, test@example.com, 12345678"
        )

        scrubbed = scrub_pii(comment)

        self.assertNotIn("ከበደ", scrubbed)
        self.assertNotIn("ሙሉጌታ", scrubbed)
        self.assertNotIn("0912345678", scrubbed)
        self.assertNotIn("071 234 5678", scrubbed)
        self.assertNotIn("test@example.com", scrubbed)
        self.assertNotIn("12345678", scrubbed)
        self.assertEqual(scrubbed.count("[PHONE_REDACTED]"), 3)
        self.assertIn("[NAME_REDACTED]", scrubbed)
        self.assertIn("[EMAIL_REDACTED]", scrubbed)
        self.assertIn("[ID_REDACTED]", scrubbed)

    def test_normalizes_homophones_and_keeps_negations(self):
        normalized = normalize_amharic("ኻ ፀ አይደለም፣ የለም። አልቻልኩም")

        self.assertEqual(normalized, "ሀ ጸ አይደለም የለም አልቻልኩም")


if __name__ == "__main__":
    unittest.main()
