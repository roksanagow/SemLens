"""Prepare reproducible English news reference tables for SemLens.

Only the builder needs fasttext==0.9.3; using the resulting TSVs does not.
Raw downloads are pinned by SHA-256. SQLite bounds memory during preparation.
Run with --help; see the News reference corpus section of README.md.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import date, datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import math
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import tarfile
import time
import unicodedata
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SOURCE_CONFIG = Path(__file__).with_name('news_baseline_source.json')
BUILDER_VERSION = 1
# Same word definition as semlens.discover.vocabulary; no model import needed.
WORDS = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*")
BOILERPLATE = re.compile(
    r'^(?:advertisement\b|all rights reserved\b|copyright\b|'
    r'sign up (?:for|to) (?:our|the newsletter)\b|'
    r'subscribe (?:now|to our|for unlimited)\b|read more\s*:|'
    r'your email address will not be published\b|accept (?:all )?cookies\b)', re.I)
FIELDS = ['sentence', 'corpus', 'sentence_id', 'source_url', 'source_domain',
          'source_date', 'date_kind', 'source_count', 'source_release']
PROVENANCE_FIELDS = ['sentence_id', 'source_sentence_id', 'source_id', 'source_url',
                     'source_domain', 'source_date_raw', 'source_date', 'date_kind']
PROBE_WORDS = ('people government work school family health money market business science '
               'technology climate energy food water home community support change power '
               'care trust freedom culture music sport children women men life bubble '
               'sustainable plane air').split()


class BuildError(Exception):
    pass


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def acquire(spec, path, *, offline=False):
    """Never reuse a changed download or leave a partial file as a valid cache."""
    path = Path(path)
    if not path.exists():
        if offline:
            raise BuildError(f'Missing cached download: {path}')
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + '.part')
        print(f'Downloading {path.name} ({spec["bytes"] / 1e6:.1f} MB)', flush=True)
        try:
            request = Request(spec['url'], headers={'User-Agent': 'SemLens-news-baseline/1.0'})
            with urlopen(request, timeout=60) as response, partial.open('wb') as out:
                total = 0
                while block := response.read(1024 * 1024):
                    total += len(block)
                    if total > spec['bytes']:
                        raise BuildError(f'Download larger than the pinned release: {path.name}')
                    out.write(block)
            if partial.stat().st_size != spec['bytes'] or digest(partial) != spec['sha256']:
                raise BuildError(f'Download does not match the pinned checksum: {path.name}')
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    if path.stat().st_size != spec['bytes'] or digest(path) != spec['sha256']:
        raise BuildError(f'Cached file does not match the pinned checksum: {path}')
    return path


def unpack(archive_path, raw, release):
    """Copy only needed regular members; never extract paths or execute import.sql."""
    suffixes = ('sentences.txt', 'sources.txt', 'inv_so.txt', 'meta.txt', 'import.sql')
    wanted = {f'{release}/{release}-{suffix}': raw / f'{release}-{suffix}' for suffix in suffixes}
    found = set()
    with tarfile.open(archive_path, 'r|gz') as archive:
        for member in archive:
            if member.name not in wanted:
                continue
            if not member.isfile() or member.name in found or member.size > 1024**3:
                raise BuildError(f'Invalid archive member: {member.name}')
            found.add(member.name)
            with archive.extractfile(member) as source, wanted[member.name].open('wb') as out:
                shutil.copyfileobj(source, out)
    if found != wanted.keys():
        raise BuildError('Source archive is missing required sentence/source files.')
    paths = {suffix: raw / f'{release}-{suffix}' for suffix in suffixes}
    sql = paths['import.sql'].read_text(encoding='utf-8')
    if not re.search(r'CREATE TABLE `inv_so`\s*\(\s*`so_id`[^\n]*\n\s*`s_id`', sql):
        raise BuildError('Unrecognised source/sentence link column order in import.sql.')
    return paths


def tsv_rows(path, columns):
    # Upstream files are tab-separated, without CSV quoting; quotations are text.
    with Path(path).open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            fields = line.rstrip('\r\n').split('\t', columns - 1)
            if len(fields) != columns:
                raise BuildError(f'{Path(path).name}, line {number}: expected {columns} columns.')
            yield fields


def source_domain(url):
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in ('http', 'https'):
            return ''
        return (parsed.hostname or '').lower().removeprefix('www.')
    except ValueError:
        return ''


def iso_date(value):
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError:
        return ''


def clean_sentence(text):
    """Conservative quality rules; retain original spelling and punctuation."""
    text = unicodedata.normalize('NFC', ' '.join(text.split()))
    words = WORDS.findall(text)
    if '\ufffd' in text or any(unicodedata.category(c) == 'Cc' for c in text):
        return None, 'encoding_or_control_characters'
    if re.search(r'<\s*/?[a-zA-Z][^>]*>', text):
        return None, 'html_markup'
    if not 5 <= len(words) <= 120:
        return None, 'outside_5_to_120_words'
    if BOILERPLATE.search(text):
        return None, 'boilerplate'
    if not any(c.isalpha() for c in text):
        return None, 'no_letters'
    return (text, len(words)), None


def stable_rank(seed, key):
    return hashlib.sha256(f'{seed}\0{key}'.encode()).hexdigest()


def language_detector(model_path):
    try:
        import fasttext
    except ImportError:
        raise BuildError('Install the builder dependency: python -m pip install fasttext==0.9.3') from None
    model = fasttext.load_model(str(model_path))

    def detect(texts):
        # Batched prediction also avoids fastText's scalar NumPy 2 copy issue.
        labels, scores = model.predict(texts, k=1)
        return [(label[0].removeprefix('__label__'), float(score[0])) for label, score in zip(labels, scores)]
    return detect


def prepare_database(db, paths, detect, seed, progress=print):
    db.executescript('''
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;
        PRAGMA temp_store=FILE;
        PRAGMA cache_size=-32000;
        CREATE TABLE sources (id INTEGER PRIMARY KEY, url TEXT, domain TEXT, raw_date TEXT, date TEXT);
        CREATE TABLE links (source_id INTEGER, original_id INTEGER, PRIMARY KEY(original_id, source_id)) WITHOUT ROWID;
        CREATE TABLE aliases (original_id INTEGER PRIMARY KEY, id INTEGER);
        CREATE TABLE sentences (id INTEGER PRIMARY KEY, text TEXT, words INTEGER,
                                identity TEXT UNIQUE, rank TEXT, language TEXT, confidence REAL);
    ''')
    report = {'rejected': Counter(), 'language_predictions': Counter()}
    progress('Reading source URLs and sentence links...', flush=True)
    db.executemany('INSERT INTO sources VALUES (?,?,?,?,?)',
                   ((int(sid), url, source_domain(url), raw, iso_date(raw))
                    for sid, url, raw in tsv_rows(paths['sources.txt'], 3)))
    db.executemany('INSERT INTO links VALUES (?,?)',
                   ((int(source), int(sentence)) for source, sentence in tsv_rows(paths['inv_so.txt'], 2)))
    missing = db.execute('SELECT COUNT(*) FROM links l LEFT JOIN sources s ON s.id=l.source_id WHERE s.id IS NULL').fetchone()[0]
    if missing:
        raise BuildError(f'{missing} sentence links refer to missing source records.')
    db.commit()
    batch = []

    def ingest():
        predictions = detect([row[1] for row in batch])
        if len(predictions) != len(batch):
            raise BuildError('Language detector returned the wrong number of predictions.')
        for (sid, text, count), (language, confidence) in zip(batch, predictions):
            report['language_predictions'][language] += 1
            if language != 'en' and confidence >= 0.8:
                report['rejected']['confident_non_english'] += 1
                continue
            identity = hashlib.sha256(text.casefold().encode()).hexdigest()
            duplicate = db.execute('SELECT id FROM sentences WHERE identity=?', (identity,)).fetchone()
            canonical = duplicate[0] if duplicate else sid
            db.execute('INSERT INTO aliases VALUES (?,?)', (sid, canonical))
            if duplicate:
                report['rejected']['normalised_duplicate'] += 1
                continue
            db.execute('INSERT INTO sentences VALUES (?,?,?,?,?,?,?)',
                       (sid, text, count, identity, stable_rank(seed, identity), language, confidence))
        batch.clear()

    count = 0
    for sid, text in tsv_rows(paths['sentences.txt'], 2):
        count += 1
        cleaned, reason = clean_sentence(text)
        if reason:
            report['rejected'][reason] += 1
        else:
            batch.append((int(sid), *cleaned))
        if len(batch) >= 1000:
            ingest()
        if count % 100000 == 0:
            db.commit()
            progress(f'Checked {count:,} candidate sentences', flush=True)
    if batch:
        ingest()
    db.executescript('''
        CREATE INDEX aliases_id ON aliases(id);
        CREATE INDEX sentences_rank ON sentences(rank);
        CREATE TABLE representative AS
            SELECT a.id, MIN(l.source_id) AS source_id,
                   COUNT(DISTINCT l.source_id) AS source_count,
                   CASE WHEN COUNT(DISTINCT s.date)=1 AND MIN(s.date)!='' THEN MIN(s.date) ELSE '' END AS date
            FROM aliases a JOIN links l ON l.original_id=a.original_id
            JOIN sources s ON s.id=l.source_id GROUP BY a.id;
        CREATE UNIQUE INDEX representative_id ON representative(id);
    ''')
    db.commit()
    report['input_sentences'] = count
    report['input_sources'] = db.execute('SELECT COUNT(*) FROM sources').fetchone()[0]
    report['unique_eligible_sentences'] = db.execute('SELECT COUNT(*) FROM sentences').fetchone()[0]
    report['without_source'] = db.execute('SELECT COUNT(*) FROM sentences s LEFT JOIN representative r ON s.id=r.id WHERE r.id IS NULL').fetchone()[0]
    report['rejected'] = dict(report['rejected'])
    report['language_predictions'] = dict(report['language_predictions'])
    report['eligible_source_domains'] = dict(db.execute('''
        SELECT src.domain, COUNT(*) FROM sentences s JOIN representative r ON r.id=s.id
        JOIN sources src ON src.id=r.source_id GROUP BY src.domain ORDER BY COUNT(*) DESC, src.domain
    '''))
    return report


def select_samples(db, sizes, domain_share):
    """Nested samples, uniformly ordered by seeded hashes with a domain ceiling.

    A representative source (lowest upstream source ID) determines the ceiling;
    all provenance links are separately exported. Revisit earlier skipped rows
    when extending a sample, because its per-domain allowance has increased.
    """
    selected, seen, domains, snapshots = [], set(), Counter(), {}
    query = '''SELECT s.id, src.domain FROM sentences s
               JOIN representative r ON r.id=s.id JOIN sources src ON src.id=r.source_id
               WHERE src.domain!='' ORDER BY s.rank, s.id'''
    for size in sorted(set(sizes)):
        ceiling = max(1, math.floor(size * domain_share))
        for sid, domain in db.execute(query):
            if sid in seen or domains[domain] >= ceiling:
                continue
            selected.append(sid)
            seen.add(sid)
            domains[domain] += 1
            if len(selected) == size:
                break
        if len(selected) != size:
            raise BuildError(f'Only {len(selected):,} usable sentences under the source cap; requested {size:,}.')
        snapshots[size] = selected.copy()
    return snapshots


def write_table(path, fields, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as out:
        writer = csv.writer(out, delimiter='\t', lineterminator='\n')
        writer.writerow(fields)
        writer.writerows(rows)


def export_sample(db, output, ids, config, seed):
    size = len(ids)
    tag = f'{size // 1000}k' if size % 1000 == 0 else str(size)
    stem = f'news_reference_{tag}'
    db.execute('DROP TABLE IF EXISTS selected')
    db.execute('CREATE TEMP TABLE selected (id INTEGER PRIMARY KEY, position INTEGER)')
    db.executemany('INSERT INTO selected VALUES (?,?)', ((sid, i) for i, sid in enumerate(ids)))
    counts, sentence_counts, domains, months, languages = (Counter() for _ in range(5))
    review, near, near_seen = [], [], {}
    review_positions = set(sorted(range(size), key=lambda i: stable_rank(seed + 1, str(i)))[:100])
    total_words = dated = multiple = uncertain = 0
    query = '''SELECT s.id,s.text,s.words,src.url,src.domain,r.date,r.source_count,s.language,s.confidence
               FROM selected chosen JOIN sentences s ON s.id=chosen.id
               JOIN representative r ON r.id=s.id JOIN sources src ON src.id=r.source_id
               ORDER BY chosen.position'''

    def rows():
        nonlocal total_words, dated, multiple, uncertain
        for i, (sid, text, words, url, domain, date_value, sources, language, confidence) in enumerate(db.execute(query)):
            sentence_id = f'{config["release"]}:{sid}'
            row = [text, 'English news reference 2024', sentence_id, url, domain, date_value,
                   config['date_kind'] if date_value else '', sources, config['release']]
            tokens = [word.casefold() for word in WORDS.findall(text)]
            counts.update(tokens)
            sentence_counts.update(set(tokens))
            total_words += words
            dated += bool(date_value)
            multiple += sources > 1
            uncertain += language != 'en' or confidence < 0.5
            languages[language] += 1
            domains[domain] += 1
            months[date_value[:7] if date_value else 'unknown_or_multiple_dates'] += 1
            if i in review_positions:
                review.append(row)
            # Flag matching token sequences (including numbers), with different
            # case/punctuation. Do not remove them without inspecting meaning.
            lexical = re.findall(r'\w+', text.casefold())
            if len(lexical) >= 10:
                key = hashlib.sha256(' '.join(lexical).encode()).digest()
                if key in near_seen:
                    near.append((near_seen[key], sentence_id, text))
                else:
                    near_seen[key] = sentence_id
            yield row

    write_table(output / f'{stem}.tsv', FIELDS, rows())
    write_table(output / f'{stem}_review.tsv', FIELDS, review)
    write_table(output / f'{stem}_near_duplicates.tsv', ['first_sentence_id', 'sentence_id', 'sentence'], near)
    write_table(output / f'{stem}_word_counts.tsv', ['word', 'occurrences', 'sentences', 'per_million_words'],
                ((word, count, sentence_counts[word], f'{count / total_words * 1e6:.4f}')
                 for word, count in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))))
    write_table(output / f'{stem}_domains.tsv', ['domain', 'sentences', 'share'],
                ((domain, count, f'{count / size:.6f}') for domain, count in domains.most_common()))
    provenance_query = '''
        SELECT a.id,a.original_id,src.id,src.url,src.domain,src.raw_date,src.date
        FROM selected chosen JOIN aliases a ON a.id=chosen.id
        JOIN links l ON l.original_id=a.original_id JOIN sources src ON src.id=l.source_id
        ORDER BY chosen.position,a.original_id,src.id'''
    write_table(output / f'{stem}_sources.tsv', PROVENANCE_FIELDS,
                ((f'{config["release"]}:{sid}', original, source, url, domain, raw, value, config['date_kind'])
                 for sid, original, source, url, domain, raw, value in db.execute(provenance_query)))
    return {'file': f'{stem}.tsv', 'sentences': size, 'words': total_words,
            'vocabulary': len(counts), 'domains': len(domains),
            'largest_domain': domains.most_common(1)[0], 'dated_sentences': dated,
            'multiple_sources': multiple, 'language_predictions': dict(languages),
            'language_uncertain': uncertain, 'months': dict(sorted(months.items())),
            'punctuation_variant_candidates': len(near),
            'probe_occurrences': {word: counts[word] for word in PROBE_WORDS}}


def build(output, config, *, sizes=(100000, 300000), seed=42, domain_share=0.05, offline=False):
    output = Path(output)
    settings = {'builder_version': BUILDER_VERSION, 'source_sha256': config['sha256'],
                'language_model_sha256': config['language_model']['sha256'],
                'sizes': sorted(set(sizes)), 'seed': seed, 'max_domain_share': domain_share,
                'word_count_bounds': [5, 120], 'reject_non_english_confidence': 0.8,
                'fasttext_version': importlib.metadata.version('fasttext')}
    if not sizes or min(sizes) < 1 or not 0 < domain_share <= 1:
        raise BuildError('Sizes must be positive and the domain share must be between 0 and 1.')
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing['settings'] != settings:
            raise BuildError('Output already contains a different build. Choose another --output directory.')
        for name, info in existing['files'].items():
            path = output / name
            if not path.is_file() or digest(path) != info['sha256']:
                raise BuildError(f'Existing output changed or missing: {name}. Choose another --output directory.')
        print('Verified existing corpus and reports; nothing to rebuild.', flush=True)
        return existing
    raw = output / 'raw'
    raw.mkdir(exist_ok=True)
    run_path = output / 'run.json'
    if run_path.exists() and json.loads(run_path.read_text()) != settings:
        raise BuildError('This directory contains an unfinished build with different settings. Choose another --output.')
    write_json(run_path, settings)
    if shutil.disk_usage(output).free < 2 * 1024**3:
        raise BuildError('Preparation needs at least 2 GB of free disk space.')
    started = time.perf_counter()
    archive = acquire(config, raw / f'{config["release"]}.tar.gz', offline=offline)
    model = acquire(config['language_model'], raw / 'lid.176.ftz', offline=offline)
    paths = unpack(archive, raw, config['release'])
    detect = language_detector(model)
    db_path = output / 'preparation.sqlite'
    db_path.unlink(missing_ok=True)  # Disposable scratch file; final files are separate.
    try:
        with sqlite3.connect(db_path) as db:
            report = prepare_database(db, paths, detect, seed)
            samples = select_samples(db, sizes, domain_share)
            report['samples'] = []
            for size, ids in samples.items():
                print(f'Writing {size:,} sentences and provenance...', flush=True)
                report['samples'].append(export_sample(db, output, ids, config, seed))
    finally:
        # sqlite3's context manager commits but does not close the connection.
        if 'db' in locals():
            db.close()
        db_path.unlink(missing_ok=True)
    report['elapsed_seconds'] = round(time.perf_counter() - started, 2)
    report['sampling'] = ('Seeded SHA-256 order over eligible unique sentences, capped by representative '
                          'source hostname within each nested sample. Original source frequencies are '
                          'altered only where the cap binds. No topic or target-word selection.')
    report['date_note'] = ('Source dates are not verified publication dates. A main-table date is blank '
                           'if linked sources disagree or have missing/invalid dates. All original dates '
                           'remain in the companion sources tables.')
    report['limitations'] = [
        'International English news/web coverage from 2024, not a balanced sample of all English.',
        'Hostnames are not ownership groups; several sites may share a publisher.',
        'Five-to-120-word filter underrepresents short utterances and very long sentences.',
        'Language detection is fallible; uncertain sentences are kept to avoid discarding names and quotations.',
        'Near-duplicate report flags identical token sequences with punctuation/case differences; it does not detect all syndicated rewrites.',
        'The available source archive contains selected sentences, not recoverable complete article context.',
    ]
    write_json(output / 'quality_report.json', report)
    write_json(output / 'source.json', config)
    summary = ['English news reference for SemLens', '', config['attribution'], '',
               'Upload news_reference_100k.tsv in Data & Model, choose a word, and Load usages.',
               'Under Usage selection options, set Maximum usages per corpus to 500 before embedding.',
               'The 300k file extends the 100k file; load only one size as your reference corpus.',
               'For Discover, start with a shortlist and inspect the sample cost before embedding.',
               'Choose source_date explicitly for time views; these are not verified publication dates.', '',
               'Keep *_sources.tsv and manifest.json with the corpus for provenance.',
               'The *_review.tsv files are reproducible random quality-review samples.',
               'The *_word_counts.tsv files count surface forms, ignoring case, without lemmatisation.', '']
    for sample in report['samples']:
        summary.append(f'{sample["file"]}: {sample["sentences"]:,} sentences, {sample["words"]:,} words, '
                       f'{sample["domains"]:,} source hostnames; {sample["dated_sentences"]:,} dated rows.')
    summary += ['', report['date_note'], '', *report['limitations'], '', config['license_note'], config['terms_url']]
    (output / 'READ_ME.txt').write_text('\n'.join(summary) + '\n', encoding='utf-8')
    files = {path.name: {'bytes': path.stat().st_size, 'sha256': digest(path)}
             for path in sorted(output.iterdir()) if path.is_file() and path.name != 'manifest.json'}
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'settings': settings,
                'source': config, 'upstream_metadata': paths['meta.txt'].read_text(encoding='utf-8'),
                'builder_sha256': digest(__file__), 'files': files,
                'samples': report['samples'], 'completed': True}
    write_json(manifest_path, manifest)
    print(f'Complete: {output}', flush=True)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / '.semlens/datasets/news_baseline')
    parser.add_argument('--sizes', type=int, nargs='+', default=[100000, 300000])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-domain-share', type=float, default=0.05)
    parser.add_argument('--offline', action='store_true', help='Use verified downloads already in output/raw.')
    args = parser.parse_args(argv)
    try:
        config = json.loads(SOURCE_CONFIG.read_text(encoding='utf-8'))
        build(args.output, config, sizes=args.sizes, seed=args.seed,
              domain_share=args.max_domain_share, offline=args.offline)
    except (BuildError, OSError, sqlite3.Error, tarfile.TarError, importlib.metadata.PackageNotFoundError) as exc:
        print(f'News baseline: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
