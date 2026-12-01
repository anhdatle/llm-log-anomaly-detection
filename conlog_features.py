from typing import Tuple

import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer


class WordCharVectorizer:
    def __init__(self) -> None:
        self.word_vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=30000)
        self.char_vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=30000)

    def fit(self, texts):
        self.word_vectorizer.fit(texts)
        self.char_vectorizer.fit(texts)
        return self

    def transform(self, texts) -> csr_matrix:
        word_x = self.word_vectorizer.transform(texts)
        char_x = self.char_vectorizer.transform(texts)
        return hstack([word_x, char_x], format="csr")

    def fit_transform(self, texts) -> csr_matrix:
        word_x = self.word_vectorizer.fit_transform(texts)
        char_x = self.char_vectorizer.fit_transform(texts)
        return hstack([word_x, char_x], format="csr")


def build_vectorizer(feature_mode: str = "tfidf_word_char") -> WordCharVectorizer:
    if feature_mode != "tfidf_word_char":
        raise ValueError(f"Unsupported feature_mode: {feature_mode}")
    return WordCharVectorizer()


def make_xy(df: pd.DataFrame, text_col: str = "window_text", label_col: str = "true_label") -> Tuple[pd.Series, pd.Series]:
    x = df[text_col].fillna("").astype(str)
    y = df[label_col].astype(int)
    return x, y
