"""Text cleaning for Tamil X (Twitter) comments."""
import re

_URL = re.compile(r"http\S+|www\S+")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#(\w+)")
# keep Tamil block (U+0B80-U+0BFF), word characters and whitespace
_NOISE = re.compile(r"[^஀-௿\s\w]")
_SPACE = re.compile(r"\s+")


def clean_tamil(text) -> str:
    """Remove URLs, @mentions, symbols and emoji; keep hashtag words and Tamil/Latin text."""
    text = str(text)
    text = _URL.sub(" ", text)
    text = _MENTION.sub(" ", text)
    text = _HASHTAG.sub(r"\1", text)
    text = _NOISE.sub(" ", text)
    return _SPACE.sub(" ", text).strip()
