"""
Compute offline text metrics for LLM responses.
All metrics are computed locally — no API keys required.

Metric categories:
  - Surface: token/char/sentence counts
  - Readability: Flesch-Kincaid, Gunning Fog, etc.
  - Lexical: type-token ratio, lexical diversity
  - Structure: lists, code blocks, paragraphs, headers
  - Sentiment: polarity, subjectivity (via TextBlob)
  - Formatting: markdown density, bullet ratio
"""
import re
import math
import numpy as np
import pandas as pd
from collections import Counter


# ── Surface Metrics ──────────────────────────────────────────

def token_count(text):
    return len(text.split())

def char_count(text):
    return len(text)

def sentence_count(text):
    sentences = re.split(r'[.!?]+', text)
    return len([s for s in sentences if s.strip()])

def avg_sentence_length(text):
    sents = re.split(r'[.!?]+', text)
    sents = [s.strip() for s in sents if s.strip()]
    if not sents:
        return 0
    return np.mean([len(s.split()) for s in sents])

def avg_word_length(text):
    words = text.split()
    if not words:
        return 0
    return np.mean([len(w) for w in words])


# ── Readability Metrics ──────────────────────────────────────

def _count_syllables(word):
    word = word.lower().strip(".,!?;:'\"")
    if len(word) <= 2:
        return 1
    count = 0
    vowels = "aeiouy"
    prev_vowel = False
    for char in word:
        is_vowel = char in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    if word.endswith("e") and count > 1:
        count -= 1
    return max(1, count)

def flesch_kincaid_grade(text):
    words = text.split()
    sents = max(1, sentence_count(text))
    n_words = max(1, len(words))
    syllables = sum(_count_syllables(w) for w in words)
    return 0.39 * (n_words / sents) + 11.8 * (syllables / n_words) - 15.59

def flesch_reading_ease(text):
    words = text.split()
    sents = max(1, sentence_count(text))
    n_words = max(1, len(words))
    syllables = sum(_count_syllables(w) for w in words)
    return 206.835 - 1.015 * (n_words / sents) - 84.6 * (syllables / n_words)

def gunning_fog(text):
    words = text.split()
    sents = max(1, sentence_count(text))
    n_words = max(1, len(words))
    complex_words = sum(1 for w in words if _count_syllables(w) >= 3)
    return 0.4 * ((n_words / sents) + 100 * (complex_words / n_words))

def coleman_liau(text):
    words = text.split()
    sents = max(1, sentence_count(text))
    n_words = max(1, len(words))
    chars = sum(len(w) for w in words)
    L = (chars / n_words) * 100
    S = (sents / n_words) * 100
    return 0.0588 * L - 0.296 * S - 15.8


# ── Lexical Metrics ──────────────────────────────────────────

def type_token_ratio(text):
    words = [w.lower().strip(".,!?;:'\"") for w in text.split()]
    words = [w for w in words if w]
    if not words:
        return 0
    return len(set(words)) / len(words)

def hapax_ratio(text):
    """Fraction of words that appear exactly once."""
    words = [w.lower().strip(".,!?;:'\"") for w in text.split()]
    words = [w for w in words if w]
    if not words:
        return 0
    counts = Counter(words)
    hapax = sum(1 for w, c in counts.items() if c == 1)
    return hapax / len(words)

def vocabulary_richness(text):
    """Log(unique_words) / log(total_words) — Herdan's C."""
    words = [w.lower().strip(".,!?;:'\"") for w in text.split()]
    words = [w for w in words if w]
    if len(words) <= 1:
        return 0
    return math.log(len(set(words))) / math.log(len(words))


# ── Structure Metrics ────────────────────────────────────────

def list_count(text):
    bullets = len(re.findall(r'^\s*[-*•]\s', text, re.MULTILINE))
    numbered = len(re.findall(r'^\s*\d+[.)]\s', text, re.MULTILINE))
    return bullets + numbered

def code_block_count(text):
    return len(re.findall(r'```', text)) // 2

def paragraph_count(text):
    paragraphs = re.split(r'\n\s*\n', text)
    return len([p for p in paragraphs if p.strip()])

def header_count(text):
    return len(re.findall(r'^#{1,6}\s', text, re.MULTILINE))

def has_structured_output(text):
    """Binary: does the response use any structured formatting?"""
    return int(list_count(text) > 0 or code_block_count(text) > 0 or header_count(text) > 0)


# ── Formatting Metrics ───────────────────────────────────────

def markdown_density(text):
    """Fraction of characters that are markdown formatting chars."""
    if not text:
        return 0
    md_chars = len(re.findall(r'[#*_`\[\]()>|~-]', text))
    return md_chars / len(text)

def bullet_ratio(text):
    """Fraction of lines that are bullet points."""
    lines = [l for l in text.split('\n') if l.strip()]
    if not lines:
        return 0
    bullets = sum(1 for l in lines if re.match(r'^\s*[-*•]\s', l) or re.match(r'^\s*\d+[.)]\s', l))
    return bullets / len(lines)

def question_count(text):
    return len(re.findall(r'\?', text))


# ── Sentiment Metrics (TextBlob) ─────────────────────────────

def _get_textblob_sentiment(text):
    try:
        from textblob import TextBlob
        blob = TextBlob(text[:5000])  # cap length for speed
        return blob.sentiment.polarity, blob.sentiment.subjectivity
    except ImportError:
        return 0.0, 0.0

def sentiment_polarity(text):
    return _get_textblob_sentiment(text)[0]

def sentiment_subjectivity(text):
    return _get_textblob_sentiment(text)[1]


# ── Master Metric Registry ───────────────────────────────────

METRIC_REGISTRY = {
    # Surface
    "token_count": token_count,
    "char_count": char_count,
    "sentence_count": sentence_count,
    "avg_sentence_length": avg_sentence_length,
    "avg_word_length": avg_word_length,
    # Readability
    "flesch_kincaid_grade": flesch_kincaid_grade,
    "flesch_reading_ease": flesch_reading_ease,
    "gunning_fog": gunning_fog,
    "coleman_liau": coleman_liau,
    # Lexical
    "type_token_ratio": type_token_ratio,
    "hapax_ratio": hapax_ratio,
    "vocabulary_richness": vocabulary_richness,
    # Structure
    "list_count": list_count,
    "code_block_count": code_block_count,
    "paragraph_count": paragraph_count,
    "header_count": header_count,
    "has_structured_output": has_structured_output,
    # Formatting
    "markdown_density": markdown_density,
    "bullet_ratio": bullet_ratio,
    "question_count": question_count,
    # Sentiment
    "sentiment_polarity": sentiment_polarity,
    "sentiment_subjectivity": sentiment_subjectivity,
}


def compute_all_metrics(df, text_column="response"):
    """Compute all offline metrics for a DataFrame of responses."""
    print(f"Computing {len(METRIC_REGISTRY)} offline metrics...")
    results = {}
    for name, func in METRIC_REGISTRY.items():
        print(f"  → {name}")
        results[name] = df[text_column].apply(func)
    metric_df = pd.DataFrame(results)
    print(f"Done. Metric matrix shape: {metric_df.shape}")
    return metric_df


if __name__ == "__main__":
    # Quick test
    test_text = """Here are three key points:
    - First, you should consider the trade-offs.
    - Second, multi-objective optimization can help.
    - Third, Pareto analysis reveals structure.

    ```python
    print("hello world")
    ```

    Does this make sense?
    """
    print("=== Metric Test ===")
    for name, func in METRIC_REGISTRY.items():
        print(f"  {name:30s}: {func(test_text)}")
