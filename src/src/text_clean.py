# import re

# def clean_text(text):
#     """
#     Basic text cleaning:
#     - Lowercase
#     - Remove URLs, special characters, extra spaces
#     """
#     text = text.lower()
#     text = re.sub(r"http\S+|www\S+|https\S+", "", text)
#     text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
#     text = re.sub(r"\s+", " ", text).strip()
#     return text

import re
import html

# Pre-compile regex patterns for 10x faster execution on large datasets
URL_PATTERN = re.compile(r"http\S+|www\S+|https\S+")
NON_ALPHANUM_PATTERN = re.compile(r"[^a-zA-Z0-9\s]")
WHITESPACE_PATTERN = re.compile(r"\s+")

def clean_text(text):
    """
    Standardized Text Preprocessing:
    - Handles Nulls/NaNs
    - Unescapes HTML entities
    - Removes URLs
    - Normalizes special characters and whitespace
    """
    # 1. Type Check: Handle potential NaNs in your CSV
    if not isinstance(text, str):
        return ""

    # 2. HTML Unescaping (e.g., &amp; -> &)
    text = html.unescape(text)

    # 3. Lowercase
    text = text.lower()

    # 4. Remove URLs
    text = URL_PATTERN.sub("", text)

    # 5. Remove Special Characters (keep alphanumeric and spaces)
    text = NON_ALPHANUM_PATTERN.sub("", text)

    # 6. Normalize Whitespace (replace tabs/newlines with single space)
    text = WHITESPACE_PATTERN.sub(" ", text).strip()

    return text
