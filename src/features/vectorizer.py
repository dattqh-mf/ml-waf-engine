from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf(cfg: dict) -> TfidfVectorizer:
    return TfidfVectorizer(**{**cfg, "ngram_range": tuple(cfg["ngram_range"])})
