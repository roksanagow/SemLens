"""Check prepared reference files through SemLens; optionally time 32 embeddings.

The embedding pilot uses an already cached model on CPU and never downloads one.
Run after build_news_baseline.py. Results go to validation.json beside the corpus.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_news_baseline import digest, write_json
from semlens.corpus_files import CorpusInput, read_corpus_file, load_corpus_inputs
from semlens.discover.vocabulary import contexts_from_texts, count_occurrences


def validate(folder, *, embed_pilot=False):
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text())
    for name, info in manifest['files'].items():
        if digest(folder / name) != info['sha256']:
            raise ValueError(f'Checksum mismatch: {name}')
    result = {'manifest_sha256': digest(folder / 'manifest.json'), 'samples': [],
              'embedding_pilot': None}
    previous_ids = set()
    pilot_data = None
    for sample in sorted(manifest['samples'], key=lambda item: item['sentences']):
        path = folder / sample['file']
        started = time.perf_counter()
        file = read_corpus_file(path.name, path.read_bytes())
        item = CorpusInput(file, 'English news reference 2024', 'sentence', 'corpus')
        ids = set(file.table.sentence_id)
        if len(file.table) != sample['sentences'] or len(ids) != sample['sentences']:
            raise ValueError(f'Unexpected row count or duplicate IDs: {path.name}')
        if not previous_ids <= ids:
            raise ValueError('Larger corpus does not contain the smaller corpus.')
        if file.table.sentence.str.casefold().duplicated().any():
            raise ValueError(f'Duplicate normalised sentences: {path.name}')
        previous_ids = ids
        counts = {}
        for word in ('health', 'bubble', 'sustainable'):
            data, texts = load_corpus_inputs([item], word, table_options={0: {'time_col': 'source_date'}})
            for usage in data.usages:
                if usage.matched_form.casefold() != word or not usage.metadata.get('source_url'):
                    raise ValueError(f'Lost target span or provenance for {word}.')
            counts[word] = len(data)
            if pilot_data is None and word == 'health':
                pilot_data = data.subset(list(range(min(32, len(data)))))
        contexts = contexts_from_texts(texts, split='paragraphs')
        discover_counts = count_occurrences(contexts)
        if len(contexts) != sample['sentences'] or sum(discover_counts.values()) != sample['words']:
            raise ValueError(f'Discover lost rows or changed word counts: {path.name}')
        result['samples'].append({'file': path.name, 'rows': len(ids), 'words': sum(discover_counts.values()),
                                  'target_usages': counts, 'all_metadata_and_spans_valid': True,
                                  'analyse_and_discover_load_seconds': round(time.perf_counter() - started, 3)})
        print(json.dumps(result['samples'][-1]), flush=True)
        del file, item, contexts, discover_counts, texts, data
        gc.collect()
    if embed_pilot:
        import torch
        from semlens.embeddings import load_model, embed_usages
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        model_id = 'pierluigic/xl-lexeme'
        print('Loading cached XL-LEXEME for the 32-usage CPU pilot...', flush=True)
        start = time.perf_counter()
        model = load_model(model_id, device='cpu', local_files_only=True)
        load_seconds = time.perf_counter() - start
        start = time.perf_counter()
        embedded = embed_usages(model, pilot_data, batch_size=4, max_length=256)
        elapsed = time.perf_counter() - start
        if not torch.isfinite(embedded.embeddings).all():
            raise ValueError('Embedding pilot produced non-finite vectors.')
        result['embedding_pilot'] = {'model': model_id, 'device': 'cpu', 'batch_size': 4,
                                     'max_length': 256, 'usages': len(pilot_data),
                                     'dimensions': embedded.dim, 'model_load_seconds': round(load_seconds, 3),
                                     'embedding_seconds': round(elapsed, 3),
                                     'rough_seconds_for_500_similar_usages': round(elapsed / len(pilot_data) * 500, 1),
                                     'note': 'Linear estimate for similar contexts on CPU; excludes model loading and is not a guarantee.'}
        print(json.dumps(result['embedding_pilot']), flush=True)
    result['peak_process_memory_mb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                                              (1e6 if sys.platform == 'darwin' else 1e3), 1)
    result['checks_passed'] = True
    write_json(folder / 'validation.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=ROOT / '.semlens/datasets/news_baseline')
    parser.add_argument('--embed-pilot', action='store_true')
    args = parser.parse_args()
    validate(args.folder, embed_pilot=args.embed_pilot)
