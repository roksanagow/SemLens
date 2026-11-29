"""A single corpus uploader, with table controls only when a table is supplied."""
from pathlib import Path

import streamlit as st

from semlens.corpus_files import CORPUS_FILE_TYPES, CorpusInput, read_corpus_file

UPLOAD_SOURCE = 'Upload files'


def corpus_uploads(key: str, *, analysis=False) -> tuple[list[CorpusInput], bool]:
    uploads = st.file_uploader('Corpus files', type=list(CORPUS_FILE_TYPES), accept_multiple_files=True, key=key,
                               help='TXT, Word DOCX, CSV or TSV; detected from the file extension. You can mix formats. '
                                    'Word paragraphs and table cells are read as text. Up to ten corpora in total.')
    inputs = []
    valid = True
    for i, upload in enumerate(uploads or []):
        prefix = f'{key}_{i}_{upload.name}'
        try:
            file = read_corpus_file(upload.name, upload.getvalue())
        except ValueError as exc:
            st.error(f'{upload.name}: {exc}')
            valid = False
            continue
        if file.encoding and file.encoding != 'UTF-8':
            st.caption(f'{file.name} was read as {file.encoding}. If accented letters look wrong, save it as UTF-8 and upload it again.')
        name = Path(file.name).stem
        if file.table is None:
            name = st.text_input(f'Corpus name for {file.name}', value=name, key=f'{prefix}_name').strip()
            inputs.append(CorpusInput(file, name))
        else:
            columns = list(file.table.columns)
            guess = next((c for candidate in ('sentence', 'text', 'body', 'content', 'document')
                          for c in columns if c.casefold() == candidate), columns[0])
            with st.expander(f'Table columns · {file.name}'):
                text_col = st.selectbox('Column of text', columns, index=columns.index(guess), key=f'{prefix}_text')
                options = [None] + [c for c in columns if c != text_col]
                candidates = ('corpus',) if analysis else ('corpus', 'period', 'decade', 'year', 'genre', 'source')
                corpus_guess = next((c for candidate in candidates
                                     for c in options if c and c.casefold() == candidate), None)
                corpus_col = st.selectbox('Column naming the corpus', options, index=options.index(corpus_guess),
                                         format_func=lambda c: c or 'All rows in one corpus', key=f'{prefix}_corpus')
                if corpus_col is None:
                    name = st.text_input('Corpus name', value=name, key=f'{prefix}_name').strip()
            inputs.append(CorpusInput(file, name, text_col, corpus_col))
    if inputs:
        st.caption('Files and table rows with the same corpus name are combined. Use different names to compare them.')
    return inputs, valid
