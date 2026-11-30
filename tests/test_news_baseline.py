"""Reference-corpus sampling, cleaning, provenance and SemLens compatibility."""
import csv
import hashlib
import json
import sqlite3

import pytest

from scripts.build_news_baseline import (BuildError, acquire, clean_sentence, export_sample,
                                        prepare_database, select_samples)
from semlens.corpus_files import CorpusInput, combine_texts, load_corpus_inputs, read_corpus_file
from semlens.discover.vocabulary import contexts_from_texts, count_occurrences


@pytest.fixture
def news_db(tmp_path):
    sources = tmp_path / 'sources.txt'
    sources.write_text('10\thttps://a.example/news\t2024-01-01\n'
                       '20\thttps://b.example/news\t2024-02-02\n'
                       '30\thttps://c.example/news\tbad-date\n', encoding='utf-8')
    sentences = tmp_path / 'sentences.txt'
    sentences.write_text('101\tThe school offered free music lessons.\n'
                         '102\tTHE SCHOOL OFFERED FREE MUSIC LESSONS.\n'
                         '103\tThe hospital opened a new wing.\n'
                         '104\tThe government announced a new policy.\n'
                         '105\tThe family moved to another city.\n'
                         '106\tThe company opened a new factory.\n'
                         '107\tThe community built a new garden.\n'
                         '108\tThe market opened earlier this morning.\n'
                         '109\tThe team won another important match.\n'
                         '110\tSubscribe now for unlimited access today.\n'
                         '111\tLes scientifiques ont découvert une nouvelle planète.\n'
                         '112\tShort fragment.\n', encoding='utf-8')
    links = tmp_path / 'links.txt'
    # Upstream inv_so has SOURCE first, SENTENCE second (not vice versa).
    links.write_text('10\t101\n20\t102\n20\t103\n10\t104\n20\t105\n'
                     '30\t106\n30\t107\n10\t108\n20\t109\n10\t110\n10\t111\n10\t112\n')
    detect = lambda texts: [('fr', .99) if text.startswith('Les ') else ('en', .95) for text in texts]
    db = sqlite3.connect(':memory:')
    report = prepare_database(db, {'sources.txt': sources, 'sentences.txt': sentences, 'inv_so.txt': links},
                              detect, 42, progress=lambda *a, **k: None)
    yield db, report
    db.close()


def test_provenance_survives_deduplication_and_dates_are_not_invented(news_db):
    db, report = news_db
    assert report['input_sentences'] == 12 and report['unique_eligible_sentences'] == 8
    assert report['rejected'] == {'boilerplate': 1, 'outside_5_to_120_words': 1,
                                  'confident_non_english': 1, 'normalised_duplicate': 1}
    assert db.execute('SELECT source_id,source_count,date FROM representative WHERE id=101').fetchone() == (10, 2, '')
    assert db.execute('SELECT date FROM representative WHERE id=106').fetchone() == ('',)
    assert db.execute('SELECT date FROM representative WHERE id=103').fetchone() == ('2024-02-02',)


def test_samples_are_reproducible_nested_and_respect_source_ceiling(news_db):
    db, _ = news_db
    samples = select_samples(db, [4, 8], .5)
    assert samples == select_samples(db, [4, 8], .5)
    assert samples[8][:4] == samples[4]
    assert len(set(samples[8])) == 8
    for size, ids in samples.items():
        from collections import Counter
        counts = Counter(db.execute('SELECT source_id FROM representative WHERE id=?', (sid,)).fetchone()[0] for sid in ids)
        assert max(counts.values()) <= size * .5
    with pytest.raises(BuildError, match='Only'):
        select_samples(db, [20], .5)


def test_export_loads_in_both_workflows_and_keeps_all_provenance(news_db, tmp_path):
    db, _ = news_db
    config = {'release': 'eng_news_fixture', 'date_kind': 'source date; meaning unverified'}
    report = export_sample(db, tmp_path, select_samples(db, [8], .5)[8], config, 42)
    path = tmp_path / report['file']
    item = CorpusInput(read_corpus_file(path.name, path.read_bytes()), 'news', 'sentence', 'corpus')
    data, texts = load_corpus_inputs([item], 'school', table_options={0: {'time_col': 'source_date'}})
    assert len(data) == 1 and data.usages[0].time is None
    assert data.usages[0].sentence_id == 'eng_news_fixture:101'
    assert data.usages[0].metadata['source_count'] == '2'
    assert texts == combine_texts([item])
    counts = count_occurrences(contexts_from_texts(texts, split='paragraphs'))
    assert counts['English news reference 2024', 'school'] == 1
    assert counts['English news reference 2024', 'hospital'] == 1
    assert report['words'] == sum(counts.values())
    with (tmp_path / 'news_reference_8_sources.tsv').open() as stream:
        links = list(csv.DictReader(stream, delimiter='\t'))
    school_links = [row for row in links if row['sentence_id'] == 'eng_news_fixture:101']
    assert {row['source_id'] for row in school_links} == {'10', '20'}
    assert {row['source_date_raw'] for row in school_links} == {'2024-01-01', '2024-02-02'}


def test_cached_download_must_match_pinned_content(tmp_path):
    path = tmp_path / 'archive'
    path.write_bytes(b'original')
    spec = {'bytes': 8, 'sha256': hashlib.sha256(b'original').hexdigest()}
    assert acquire(spec, path, offline=True) == path
    path.write_bytes(b'modified')
    with pytest.raises(BuildError, match='checksum'):
        acquire(spec, path, offline=True)
    with pytest.raises(BuildError, match='Missing cached'):
        acquire(spec, tmp_path / 'absent', offline=True)


def test_cleaning_preserves_spelling_punctuation_and_numbers():
    text = '“May”, she said, “costs £100—not £200.”'
    cleaned, reason = clean_sentence(text)
    assert reason is None and cleaned[0] == text
    assert clean_sentence('Please <b>read</b> the news article today.')[1] == 'html_markup'
