"""Descriptive contrasts between whole usage contexts, using binary TF-IDF.

Each distinct context text counts once per corpus. A term's weight is its
presence (0 or 1) times log((1 + N) / (1 + document frequency)) + 1. We compare
the mean weights in the two corpora, so corpus size and repetition inside a
sentence do not confer an advantage. These are context descriptions, not
attributions of an embedding score or tests of statistical significance.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .data_loading import occurrence_pattern


WORDS = re.compile(r"[^\W\d_]+(?:[’'-][^\W\d_]+)*", re.UNICODE)
COLUMNS = ['term', 'count_a', 'count_b', 'weight_a', 'weight_b', 'difference']


def context_terms(text: str, *, target, stop_words=frozenset()) -> list[str]:
    """Words and adjacent two-word phrases, excluding the target and its forms.

    Excluded words and punctuation break phrases: removing a target must not
    invent a phrase out of the words on either side of it. A stop list is
    optional, so the same tokenizer can be used for other languages.
    """
    excluded = [m.span() for m in target.finditer(text)]
    terms = []
    previous = None
    for match in WORDS.finditer(text):
        word = match.group().casefold()
        if len(word) < 2 or word in stop_words or any(match.start() < end and match.end() > start for start, end in excluded):
            previous = None
            continue
        terms.append(word)
        if previous is not None and text[previous.end():match.start()].isspace():
            terms.append(previous.group().casefold() + ' ' + word)
        previous = match
    return terms


@dataclass
class ContextContrast:
    table: pd.DataFrame
    contexts_a: tuple[str, ...]
    contexts_b: tuple[str, ...]


def compare_contexts(sentences_a, sentences_b, word: str, forms=(), *, min_contexts: int = 2, stop_words=()) -> ContextContrast:
    """Contrast mean binary TF-IDF on one shared vocabulary and IDF fit.

    Keep terms present in at least ``min_contexts`` texts on their favoured
    side, and in at most 80% of the combined texts. Positive differences favour
    A; negative ones favour B. Identical contexts count once within each corpus.
    """
    if min_contexts < 1:
        raise ValueError('Use at least one context for the minimum count.')
    a, b = tuple(dict.fromkeys(sentences_a)), tuple(dict.fromkeys(sentences_b))
    empty = ContextContrast(pd.DataFrame(columns=COLUMNS), a, b)
    if not a or not b or min_contexts > .8 * (len(a) + len(b)):
        return empty
    analyzer = partial(context_terms, target=occurrence_pattern(word, forms), stop_words=frozenset(stop_words))
    vectorizer = TfidfVectorizer(analyzer=analyzer, binary=True, norm=None,
                                 min_df=min_contexts, max_df=.8, dtype=np.float64)
    try:
        weights = vectorizer.fit_transform(a + b)
    except ValueError as exc:
        if 'empty vocabulary' in str(exc) or 'After pruning, no terms remain' in str(exc):
            return empty
        raise
    counts_a = np.asarray((weights[:len(a)] > 0).sum(axis=0)).ravel()
    counts_b = np.asarray((weights[len(a):] > 0).sum(axis=0)).ravel()
    mean_a = np.asarray(weights[:len(a)].mean(axis=0)).ravel()
    mean_b = np.asarray(weights[len(a):].mean(axis=0)).ravel()
    difference = mean_a - mean_b
    keep = ((difference > 1e-12) & (counts_a >= min_contexts)) | ((difference < -1e-12) & (counts_b >= min_contexts))
    table = pd.DataFrame(dict(term=vectorizer.get_feature_names_out(), count_a=counts_a,
                              count_b=counts_b, weight_a=mean_a, weight_b=mean_b, difference=difference))
    table = table[keep].sort_values(['difference', 'term'], ascending=[False, True], kind='stable').reset_index(drop=True)
    return ContextContrast(table, a, b)
