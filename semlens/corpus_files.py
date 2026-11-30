"""The corpus document and table formats shared by Analyse and Discover."""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

import pandas as pd

from .data_loading import (TargetWordData, corpus_sentences, decode_text, load_from_csv,
                          occurrence_pattern, select_usages, validate_corpus_names)

CORPUS_FILE_TYPES = ('txt', 'docx', 'csv', 'tsv')
TABLE_FILE_TYPES = ('csv', 'tsv')


def table_delimiter(name: str) -> str:
    return '\t' if Path(name).suffix.lower() in {'.tsv', '.tab'} else ','


def _docx_text(content: bytes) -> str:
    """Read body paragraphs and table cells in document order, without formatting.

    Only the main document part is read: headers, footers and embedded objects
    are not corpus text. Deleted revisions and field instructions are omitted;
    visible hyperlink text, inserted text, tabs and manual breaks are retained.
    """
    try:
        with ZipFile(io.BytesIO(content)) as archive:
            root = ET.fromstring(archive.read('word/document.xml'))
    except (BadZipFile, KeyError, ET.ParseError, RuntimeError, NotImplementedError, OSError) as exc:
        raise ValueError('Could not read this Word document. Save it as a .docx file and upload it again.') from exc
    namespaces = {'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
                  'http://purl.oclc.org/ooxml/wordprocessingml/main'}
    namespace = root.tag.partition('}')[0].removeprefix('{')
    if namespace not in namespaces or root.tag != f'{{{namespace}}}document':
        raise ValueError('This file does not contain a Word document.')
    q = lambda tag: f'{{{namespace}}}{tag}'
    body = root.find(q('body'))
    if body is None:
        raise ValueError('This Word document has no document body.')
    skipped = {q(tag) for tag in ('del', 'moveFrom', 'drawing', 'pict', 'object')}
    separators = {q('tab'): '\t', q('br'): '\n', q('cr'): '\n', q('noBreakHyphen'): '\u2011'}

    def text(node):
        if node.tag in skipped:
            return ''
        if node.tag == q('t'):
            return node.text or ''
        if node.tag in separators:
            return separators[node.tag]
        return ''.join(text(child) for child in node)

    def paragraphs(node):
        if node.tag in skipped:
            return
        if node.tag == q('p'):
            value = text(node).strip()
            if value:
                yield value
        else:
            for child in node:
                yield from paragraphs(child)

    result = '\n\n'.join(paragraphs(body))
    if not result.strip():
        raise ValueError('This Word document has no readable paragraph or table text.')
    return result


@dataclass
class CorpusFile:
    name: str
    kind: str
    text: str
    encoding: str | None = None
    table: pd.DataFrame | None = None


def read_corpus_file(name: str, content: bytes) -> CorpusFile:
    """Detect the format from its extension; binary Word files are never decoded as text."""
    kind = Path(name).suffix.lower().lstrip('.')
    if kind not in CORPUS_FILE_TYPES:
        raise ValueError('Choose a TXT, DOCX, CSV or TSV corpus file.')
    if kind == 'docx':
        return CorpusFile(name, kind, _docx_text(content))
    text, encoding = decode_text(content)
    if kind == 'txt':
        if not text.strip():
            raise ValueError('This text file is empty.')
        return CorpusFile(name, kind, text, encoding)
    delimiter = table_delimiter(name)
    header = next(csv.reader(io.StringIO(text), delimiter=delimiter), [])
    if not header or any(not c.strip() for c in header) or len(set(header)) != len(header):
        raise ValueError('The table needs non-empty, unique column names in its first row.')
    try:
        table = pd.read_csv(io.StringIO(text), sep=delimiter, dtype=str, keep_default_na=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f'The table could not be read: {exc}') from exc
    if table.empty:
        raise ValueError('The table has no rows.')
    return CorpusFile(name, kind, text, encoding, table)


@dataclass
class CorpusInput:
    file: CorpusFile
    corpus: str
    text_col: str = 'sentence'
    corpus_col: str | None = None

    def texts(self) -> dict[str, str]:
        if self.file.table is None:
            return {self.corpus: self.file.text}
        table = self.file.table
        groups = (table.groupby(self.corpus_col, sort=False)[self.text_col] if self.corpus_col
                  else [(self.corpus, table[self.text_col])])
        return {str(name): '\n\n'.join(text for text in values if text.strip()) for name, values in groups}


def combine_texts(inputs: list[CorpusInput]) -> dict[str, str]:
    """Files and table rows sharing a corpus name contribute to that corpus."""
    texts = {}
    for item in inputs:
        for name, text in item.texts().items():
            texts[name] = '\n\n'.join(filter(None, [texts.get(name, ''), text]))
    validate_corpus_names(list(texts))
    return texts


def load_corpus_inputs(inputs: list[CorpusInput], word: str, *, forms=None, split='auto',
                       match_case=False, table_options=None) -> tuple[TargetWordData, dict[str, str]]:
    """Combine documents and usage tables while preserving table offsets and metadata."""
    table_options = table_options or {}
    raw = [item for item in inputs if item.file.table is None]
    texts = combine_texts(raw) if raw else {}
    usages, order, time_labels = [], [], []
    pattern = occurrence_pattern(word, forms, match_case=match_case)
    if raw:
        records = corpus_sentences(texts, split=split)
        matching = [record for record in records if pattern.search(record.sentence)]
        if matching:
            data = select_usages(matching, word, forms, match_case=match_case)
            usages.extend(data.usages)
            order.extend(data.corpus_labels)
    for i, item in enumerate(inputs):
        if item.file.table is None:
            continue
        frame = item.file.table.copy()
        options = table_options.get(i, {})
        corpus_col = item.corpus_col
        if corpus_col is None and not options.get('periods'):
            corpus_col = '__semlens_corpus'
            while corpus_col in frame:
                corpus_col += '_'
            frame[corpus_col] = item.corpus
        # Assign identities before filtering, so a sentence keeps its identity
        # when a different target is selected from the same general corpus.
        if 'sentence_id' not in frame:
            prefix = f'{item.file.name}:' if len(inputs) > 1 else ''
            frame['sentence_id'] = [f'{prefix}{row}' for row in range(len(frame))]
        use_periods = bool(options.get('time_col') and options.get('periods'))
        if not use_periods:
            # Keep the complete source for subsequent words and frequency
            # denominators, including sentences without the current target.
            for name, values in frame.groupby(corpus_col, sort=False)[item.text_col]:
                text = '\n\n'.join(value for value in values if value.strip())
                texts[str(name)] = '\n\n'.join(filter(None, [texts.get(str(name), ''), text]))
        matching = frame[item.text_col].map(lambda text: bool(pattern.search(text)))
        # Explicit usage rows remain strict: malformed offsets must still be
        # reported, and an explicit span may identify a non-literal target.
        for column in (options.get('start_col', 'start'), options.get('end_col', 'end')):
            if column in frame:
                matching |= frame[column].ne('')
        frame = frame.loc[matching]
        if frame.empty:
            continue
        try:
            data = load_from_csv(io.StringIO(frame.to_csv(index=False)), word, sentence_col=item.text_col,
                                 corpus_col=corpus_col, forms=forms, match_case=match_case, **options)
        except ValueError as exc:
            raise ValueError(f'{item.file.name}: {exc}') from exc
        usages.extend(data.usages)
        order.extend(data.corpus_labels)
        if data.time_label:
            time_labels.append(data.time_label)
        if use_periods:
            # Period labels are assigned by the usage loader. Multiple target
            # occurrences in one row still contribute only one context.
            seen, groups = set(), {}
            for usage in data.usages:
                identity = (usage.corpus, usage.sentence_id, usage.sentence)
                if identity not in seen:
                    groups.setdefault(usage.corpus, []).append(usage.sentence)
                    seen.add(identity)
            for name, sentences in groups.items():
                texts[name] = '\n\n'.join(filter(None, [texts.get(name, ''), '\n\n'.join(sentences)]))
    validate_corpus_names(list(texts))
    if not usages:
        raise ValueError(f'No sentences containing {word!r} found. Add other forms if needed.')
    data = TargetWordData(word, usages, order, list(forms or []), ', '.join(dict.fromkeys(time_labels)))
    return data, texts
