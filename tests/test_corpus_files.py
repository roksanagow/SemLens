"""Corpus uploads share format detection, text extraction and safe UI routing."""
import io
from pathlib import Path
from zipfile import ZipFile

import pytest
from streamlit.testing.v1 import AppTest

from semlens.corpus_files import (CORPUS_FILE_TYPES, CorpusInput, combine_texts,
                                  load_corpus_inputs, read_corpus_file)
from semlens.data_loading import corpus_sentences
from tests.test_app import widget


NS = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'


def docx(body, namespace=NS):
    out = io.BytesIO()
    with ZipFile(out, 'w') as archive:
        archive.writestr('word/document.xml', f'<w:document xmlns:w="{namespace}"><w:body>{body}</w:body></w:document>')
        archive.writestr('word/header1.xml', '<header>This must not become corpus text.</header>')
    return out.getvalue()


def paragraph(text):
    from xml.sax.saxutils import escape
    return f'<w:p><w:r><w:t>{escape(text)}</w:t></w:r></w:p>'


def upload(name, content):
    obj = io.BytesIO(content)
    obj.name = name
    return obj


def mock_uploads(monkeypatch, files):
    import streamlit as st
    original = st.file_uploader
    def uploader(label, *args, **kwargs):
        if label == 'Corpus files':
            assert set(kwargs['type']) == set(CORPUS_FILE_TYPES)
            assert kwargs['accept_multiple_files']
            return files
        return original(label, *args, **kwargs)
    monkeypatch.setattr(st, 'file_uploader', uploader)


@pytest.mark.parametrize('namespace', [NS, 'http://purl.oclc.org/ooxml/wordprocessingml/main'])
def test_word_paragraphs_tables_hyperlinks_and_revisions_keep_visible_text_in_order(namespace):
    body = (paragraph('Title without punctuation') +
            '<w:p><w:r><w:t>A bu</w:t></w:r><w:r><w:t>bble café.</w:t><w:tab/></w:r>'
            '<w:hyperlink><w:r><w:t>Linked text</w:t><w:br/><w:t>New line.</w:t></w:r></w:hyperlink>'
            '<w:del><w:r><w:delText>removed</w:delText></w:r></w:del>'
            '<w:moveFrom><w:r><w:t>old copy</w:t></w:r></w:moveFrom>'
            '<w:ins><w:r><w:t> Added.</w:t></w:r></w:ins><w:r><w:instrText>HYPERLINK code</w:instrText></w:r></w:p>'
            '<w:tbl><w:tr><w:tc>' + paragraph('First cell.') + '</w:tc><w:tc>' + paragraph('Second cell.') +
            '<w:tbl><w:tr><w:tc>' + paragraph('Nested cell.') + '</w:tc></w:tr></w:tbl></w:tc></w:tr></w:tbl>' +
            paragraph('最後の段落。'))
    file = read_corpus_file('corpus.DOCX', docx(body, namespace))
    assert file.text == ('Title without punctuation\n\nA bubble café.\tLinked text\nNew line. Added.\n\n'
                         'First cell.\n\nSecond cell.\n\nNested cell.\n\n最後の段落。')
    assert file.encoding is None and file.table is None
    contexts = corpus_sentences({'c': file.text}, split='paragraphs')
    assert len(contexts) == 6 and contexts[0].sentence == 'Title without punctuation'


@pytest.mark.parametrize('content', [b'not a Word file', docx(''), docx('<w:p>')])
def test_invalid_or_empty_word_files_are_readable_errors(content):
    with pytest.raises(ValueError, match='Word document'):
        read_corpus_file('broken.docx', content)


@pytest.mark.parametrize('encoding', ['utf-8-sig', 'utf-16', 'cp1252'])
def test_text_encodings_still_work(encoding):
    assert read_corpus_file('old.TXT', 'A café bubble.'.encode(encoding)).text == 'A café bubble.'


@pytest.mark.parametrize('extension,delimiter', [('CSV', ','), ('TSV', '\t')])
def test_tables_detect_delimiters_and_keep_quoted_multiline_text(extension, delimiter):
    import csv
    out = io.StringIO()
    writer = csv.writer(out, delimiter=delimiter)
    writer.writerow(['sentence', 'corpus', 'title'])
    writer.writerow(['A bubble, then\na balloon.', 'old', 'café'])
    file = read_corpus_file(f'corpus.{extension}', out.getvalue().encode('utf-16'))
    assert file.table.iloc[0].to_dict() == {'sentence': 'A bubble, then\na balloon.', 'corpus': 'old', 'title': 'café'}


def test_mixed_documents_and_tables_keep_spans_dates_metadata_and_repeated_occurrences():
    items = [CorpusInput(read_corpus_file('old.txt', b'A bubble. Another bubble.'), 'old'),
             CorpusInput(read_corpus_file('new.docx', docx(paragraph('A bubble rose.'))), 'new'),
             CorpusInput(read_corpus_file('usages.tsv', b'sentence\tcorpus\tstart\tend\tdate\ttitle\n'
                                          b'bubble then bubble\tnew\t12\t18\t2024-02-03\tSelected second\n'),
                         'usages', 'sentence', 'corpus')]
    data, texts = load_corpus_inputs(items, 'bubble', table_options={2: {'time_col': 'date'}})
    assert len(data) == 4 and data.corpus_labels == ['old', 'new']
    assert data.usages[-1].char_span == (12, 18)
    assert data.usages[-1].metadata['title'] == 'Selected second' and data.usages[-1].time > 2024
    assert 'A bubble rose.' in texts['new'] and 'bubble then bubble' in texts['new']
    # Discover reads every word in the same document/table content.
    from semlens.discover.vocabulary import contexts_from_texts, count_occurrences
    counts = count_occurrences(contexts_from_texts(combine_texts(items)))
    assert counts['old', 'bubble'] == 2 and counts['new', 'bubble'] == 3


def test_tables_use_custom_columns_and_filename_without_a_corpus_column():
    item = CorpusInput(read_corpus_file('texts.csv', b'body,title\nA bubble.,Document one\n'), 'texts', 'body')
    data, texts = load_corpus_inputs([item], 'bubble')
    assert data.corpus_labels == ['texts'] and data.usages[0].metadata == {'title': 'Document one'}
    assert texts == {'texts': 'A bubble.'}


def test_general_news_table_selects_targets_but_keeps_full_source_and_stable_ids():
    content = (b'sentence\tcorpus\tsource_date\tsource_url\n'
               b'The school opened.\tnews\t2024-01-01\thttps://example.org/1\n'
               b'A bubble then bubble.\tnews\t2024-02-03\thttps://example.org/2\n'
               b'The hospital expanded.\tnews\t2024-03-04\thttps://example.org/3\n')
    item = CorpusInput(read_corpus_file('news.tsv', content), 'news', 'sentence', 'corpus')
    data, texts = load_corpus_inputs([item], 'bubble', table_options={0: {'time_col': 'source_date'}})
    assert len(data) == 2 and {u.sentence_id for u in data.usages} == {'1'}
    assert data.times[0] > 2024 and data.usages[0].metadata['source_url'].endswith('/2')
    assert texts == combine_texts([item])
    school, _ = load_corpus_inputs([item], 'school')
    assert school.usages[0].sentence_id == '0'
    with pytest.raises(ValueError, match='No sentences containing'):
        load_corpus_inputs([item], 'missing')


def test_general_table_does_not_hide_invalid_explicit_offsets():
    item = CorpusInput(read_corpus_file('bad.tsv', b'sentence\tstart\tend\nA school.\t2\t\n'), 'news')
    with pytest.raises(ValueError, match='both start and end'):
        load_corpus_inputs([item], 'bubble')


def test_combined_files_enforce_the_corpus_limit():
    items = [CorpusInput(read_corpus_file(f'{i}.txt', b'A bubble.'), str(i)) for i in range(11)]
    with pytest.raises(ValueError, match='10'):
        combine_texts(items)
    with pytest.raises(ValueError, match='10'):
        load_corpus_inputs(items, 'bubble')


def test_unified_options_keep_paste_and_embeddings_separate_and_advertise_all_formats():
    at = AppTest.from_file('semlens/app/app.py', default_timeout=60).run()
    source = widget(at, 'selectbox', 'Data source')
    assert source.value == 'Upload files'
    assert {'Upload files', 'Paste sentences', 'Pre-computed embeddings'} <= set(source.options)
    assert not any('CSV' in option or 'raw corpora' in option for option in source.options)
    assert set(at.get('file_uploader')[0].proto.type) == {'.txt', '.docx', '.csv', '.tsv'}
    at.sidebar.radio(key='section').set_value('Discover related words').run()
    assert not at.exception
    assert {'Upload files', 'Paste sentences'} <= set(at.selectbox(key='dv_source_choice').options)
    assert set(at.get('file_uploader')[0].proto.type) == {'.txt', '.docx', '.csv', '.tsv'}


def test_analysis_accepts_mixed_files_without_a_format_selector(monkeypatch):
    files = [upload('old.txt', b'A bubble rose.'),
             upload('new.docx', docx(paragraph('A bubble burst.'))),
             upload('more.TSV', b'sentence\tcorpus\tstart\tend\ttitle\nbubble then bubble\tnew\t12\t18\tsecond\n')]
    mock_uploads(monkeypatch, files)
    at = AppTest.from_file('semlens/app/app.py', default_timeout=60).run()
    widget(at, 'text_input', 'Target word').set_value('bubble').run()
    widget(at, 'button', 'Load usages').click().run()
    assert not at.exception and not at.error
    data = at.session_state['target_word_data']
    assert len(data) == 3 and data.corpus_labels == ['old', 'new']
    assert data.usages[-1].char_span == (12, 18) and data.usages[-1].metadata['title'] == 'second'
    widget(at, 'selectbox', 'Data source').set_value('Paste sentences').run()
    assert not at.exception and widget(at, 'text_area', 'Sentences (one per line)')
    widget(at, 'selectbox', 'Data source').set_value('Pre-computed embeddings').run()
    assert not at.exception and {e.proto.label for e in at.get('file_uploader')} == {'Embeddings', 'Matching sentence metadata'}, [(e.label,e.value) for e in at.selectbox]


def test_discover_reads_the_same_mixed_formats_and_guesses_table_columns(monkeypatch):
    files = [upload('old.docx', docx(paragraph('A café bubble.'))), upload('new.txt', b'A bubble rose.'),
             upload('more.CSV', b'content,genre\nA bubble burst.,new\n')]
    mock_uploads(monkeypatch, files)
    at = AppTest.from_file('semlens/app/app.py', default_timeout=60).run()
    at.sidebar.radio(key='section').set_value('Discover related words').run()
    widget(at, 'button', 'Read the corpora').click().run()
    assert not at.exception and not at.error
    assert at.session_state['dv_counts']['new', 'bubble'] == 2
    assert at.session_state['dv_counts']['old', 'café'] == 1
    assert len(at.session_state['dv_contexts']) == 3


def test_corrupt_uploads_do_not_offer_partial_loading(monkeypatch):
    mock_uploads(monkeypatch, [upload('valid.txt', b'A bubble.'), upload('broken.docx', b'no')])
    at = AppTest.from_file('semlens/app/app.py', default_timeout=60).run()
    assert not at.exception and any('broken.docx' in e.value for e in at.error)
    assert widget(at, 'button', 'Load usages').disabled
    at.sidebar.radio(key='section').set_value('Discover related words').run()
    assert not at.exception and any('broken.docx' in e.value for e in at.error)
    assert not any(b.label == 'Read the corpora' for b in at.button)


def test_table_dates_still_form_periods_in_the_unified_uploader(monkeypatch):
    mock_uploads(monkeypatch, [upload('dates.csv', b'sentence,date\nA bubble rose.,2000\nA bubble burst.,2020\n')])
    at = AppTest.from_file('semlens/app/app.py', default_timeout=60).run()
    widget(at, 'text_input', 'Target word').set_value('bubble').run()
    widget(at, 'button', 'Load usages').click().run()
    assert not at.exception and not at.error
    data = at.session_state['target_word_data']
    assert data.times == [2000, 2020] and len(data.corpus_labels) == 2
