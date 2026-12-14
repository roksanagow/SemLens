"""Build a small, public-domain demo dataset: five English words in Project Gutenberg fiction, in two periods.

The words are *car*, *machine*, *gas*, *awful* and *nice*. Books are English or American
literature (Library of Congress classes PR and PS) tagged as fiction in the Gutenberg
catalogue. Gutenberg gives no publication dates, so books are dated by their author:

* 1800-1870: authors born 1770-1815;
* 1880-1930: authors born 1855-1890.

Every author died before 1956, so the books are in the public domain in the US (where
Gutenberg is) and in the UK and EU (life + 70 years). Sentences come from a random
sample of books, at most a few per word from any one book, up to 100 per word and
period. They are embedded with XL-LEXEME like the DWUG demo (scripts/build_demo_data.py)
and written in the same format, which app/demo.py reads, together with ``about.json``
(the demo's wording) and ``books.tsv`` (every book used, for attribution).

    .venv/bin/python scripts/build_gutenberg_demo.py            # download, sample, embed
    .venv/bin/python scripts/build_gutenberg_demo.py --definitions-only

Downloads are cached in .semlens/datasets/gutenberg/ and come from a Gutenberg mirror,
as Project Gutenberg asks of automated downloads.
"""
from __future__ import annotations
import argparse
import csv
import io
import json
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from build_demo_data import MODEL, embed_word_definitions, read_definitions  # noqa: E402
from semlens.data_loading import load_from_csv  # noqa: E402
from semlens.embeddings import embed_usages, load_model  # noqa: E402

CATALOGUE = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv"
MIRROR = "https://mirrors.xmission.com/gutenberg"
# word: (forms, part of speech)
WORDS = {"car": (r"cars?", "noun"), "machine": (r"machines?", "noun"), "gas": (r"gas(?:es)?", "noun"),
         "awful": (r"awful", "adjective"), "nice": (r"nice", "adjective")}
PERIODS = {"1800-1870": (1770, 1815), "1880-1930": (1855, 1890)}
PER_PERIOD = 100
PER_BOOK = 4
ABBREVIATIONS = re.compile(r"\b(?:Mr|Mrs|Messrs|Dr|St|Mme|Mlle|Capt|Col|Gen|Rev|Prof|Sr|Jr|No|vs|etc|Lieut|Sgt|Hon|Esq)$")
SENTENCE_END = re.compile(r"[.!?]+[\"'”’)\]]*\s+(?=[\"'“‘(\[]?[A-Z0-9])")


def lifespan(author: str):
    match = re.search(r"(\d{4})\??-(\d{4})", author or "")
    return (int(match.group(1)), int(match.group(2))) if match else None


def choose_books(catalogue: Path, seed: int) -> pd.DataFrame:
    """Every eligible book, each period in a random order."""
    rows = []
    with catalogue.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["Type"] != "Text" or row["Language"] != "en" or not re.search(r"\bP[RS]\b", row["LoCC"]):
                continue
            if "fiction" not in (row["Subjects"] + " " + row["Bookshelves"]).lower():
                continue
            author = (row["Authors"] or "").split(";")[0].strip()
            years = lifespan(author)
            if not years or years[1] >= 1956:
                continue
            for period, (first, last) in PERIODS.items():
                if first <= years[0] <= last:
                    rows.append({"gutenberg_id": row["Text#"], "title": " ".join(row["Title"].split()), "author": author,
                                 "born": years[0], "died": years[1], "corpus": period})
    pool = pd.DataFrame(rows)
    rng = random.Random(seed)
    chosen = []
    for period, group in pool.groupby("corpus"):
        order = list(group.index)
        rng.shuffle(order)
        chosen.append(pool.loc[order])  # all, in random order; downloading stops at the number wanted
    return pd.concat(chosen)


def download(book_id: str, cache: Path) -> str | None:
    path = cache / f"{book_id}.txt"
    if path.is_file():
        return path.read_text(encoding="utf-8", errors="ignore")
    folder = "/".join(book_id[:-1]) if len(book_id) > 1 else "0"
    for name in (f"{book_id}-0.txt", f"{book_id}.txt", f"{book_id}-8.txt"):
        try:
            data = urllib.request.urlopen(f"{MIRROR}/{folder}/{book_id}/{name}", timeout=60).read()
        except Exception:
            continue
        text = data.decode("utf-8", errors="ignore") if name.endswith("-0.txt") else data.decode("latin-1")
        path.write_text(text, encoding="utf-8")
        time.sleep(0.4)  # be gentle with the mirror
        return text
    return None


def body(text: str) -> str:
    start = re.search(r"\*\*\* ?START OF[^\n]*", text)
    end = re.search(r"\*\*\* ?END OF", text)
    return text[start.end() if start else 0:end.start() if end else len(text)]


def sentences(text: str):
    """Sentences of the book's paragraphs, with hard line breaks, italics marks and bracketed notes removed."""
    for paragraph in re.split(r"\n\s*\n", body(text)):
        paragraph = " ".join(paragraph.split())
        paragraph = re.sub(r"_([^_]+)_", r"\1", paragraph)
        paragraph = re.sub(r"\[(?:Illustration|Footnote|Sidenote)[^\]]*\]", "", paragraph).strip()
        if len(paragraph.split()) < 6 or sum(c.isupper() for c in paragraph) > 0.5 * sum(c.isalpha() for c in paragraph):
            continue
        start = 0
        for match in SENTENCE_END.finditer(paragraph):
            if ABBREVIATIONS.search(paragraph[start:match.start()]):
                continue
            yield paragraph[start:match.end()].strip()
            start = match.end()
        yield paragraph[start:].strip()


# Function words that mark a sentence as French: novels quote French, where *car* means "because".
FRENCH = {"je", "vous", "nous", "est", "c'est", "n'est", "pas", "que", "qui", "les", "une", "avec", "mais", "pour", "par",
          "dans", "sur", "ne", "il", "elle", "mon", "ma", "mes", "ces", "cette", "tenez", "monsieur", "madame", "dieu"}


def french(sentence: str) -> bool:
    words = [w.strip(".,;:!?\"'“”‘’()-").lower().replace("’", "'") for w in sentence.split()]
    return sum(w in FRENCH for w in words) >= 2


def find_usages(text: str, book: dict, patterns: dict[str, re.Pattern]):
    seen = set()
    for sentence in sentences(text):
        words = len(sentence.split())
        if not 6 <= words <= 90 or len(sentence) > 600 or "gutenberg" in sentence.lower() or sentence in seen:
            continue
        seen.add(sentence)
        if french(sentence):
            continue
        for word, pattern in patterns.items():
            for match in pattern.finditer(sentence):
                form = match.group(0)
                # Dialect spellings such as car' (care) or car'ots (carrots); a possessive -'s or plural -s' is kept.
                after = sentence[match.end():match.end() + 2]
                if after[:1] in ("'", "’") and after[1:2] != "s" and not form.lower().endswith("s"):
                    continue
                # Lower case, or capitalised at the start of the sentence: not the city of Nice or a name.
                opening = sentence[:match.start()].strip("\"'“‘( ")
                if form != form.lower() and (opening or form.isupper()):
                    continue
                yield word, {"sentence": sentence, "corpus": book["corpus"], "start": match.start(), "end": match.end(),
                             "title": book["title"], "author": book["author"], "gutenberg_id": book["gutenberg_id"],
                             "url": f"https://www.gutenberg.org/ebooks/{book['gutenberg_id']}"}
                break  # one usage of a word per sentence


def collect(args) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    cache = args.cache
    cache.mkdir(parents=True, exist_ok=True)
    catalogue = cache / "pg_catalog.csv"
    if not catalogue.is_file():
        catalogue.write_bytes(urllib.request.urlopen(CATALOGUE, timeout=120).read())
    books = choose_books(catalogue, args.seed)
    wanted = {"1800-1870": args.books_early, "1880-1930": args.books_late}
    patterns = {w: re.compile(r"(?<![A-Za-z])(?:" + forms + r")(?![A-Za-z])", re.I) for w, (forms, _) in WORDS.items()}
    found = {w: [] for w in WORDS}
    used = []
    for period, group in books.groupby("corpus", sort=False):
        got = 0
        for book in group.to_dict(orient="records"):
            if got >= wanted[period]:
                break
            text = download(book["gutenberg_id"], cache)
            if not text or len(text) < 50_000:
                continue
            got += 1
            used.append(book)
            for word, row in find_usages(text, book, patterns):
                found[word].append(row)
        print(f"{period}: {got} books", flush=True)
    rng = random.Random(args.seed)
    tables = {}
    for word, rows in found.items():
        picked = []
        for period in PERIODS:
            candidates = [r for r in rows if r["corpus"] == period]
            rng.shuffle(candidates)
            per_book = {}
            for row in candidates:
                if len([p for p in picked if p["corpus"] == period]) >= PER_PERIOD:
                    break
                if per_book.get(row["gutenberg_id"], 0) < PER_BOOK:
                    per_book[row["gutenberg_id"]] = per_book.get(row["gutenberg_id"], 0) + 1
                    picked.append(row)
        table = pd.DataFrame(picked).sort_values(["corpus", "author", "title", "start"], kind="stable").reset_index(drop=True)
        tables[word] = table
        counts = table.corpus.value_counts().to_dict()
        print(f"{word}: {counts} sampled from {sum(r['corpus'] == p for r in rows for p in PERIODS)} found", flush=True)
    return tables, pd.DataFrame(used)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", type=Path, default=ROOT / ".semlens" / "datasets" / "gutenberg")
    parser.add_argument("--definitions", type=Path, default=ROOT / "demo" / "gutenberg" / "definitions")
    parser.add_argument("--out", type=Path, default=ROOT / "demo" / "gutenberg" / "data")
    parser.add_argument("--books-early", type=int, default=220)
    parser.add_argument("--books-late", type=int, default=160)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--definitions-only", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    if not args.definitions_only:
        tables, books = collect(args)
    model = load_model(MODEL, device=args.device, local_files_only=True)
    words = []
    for word, (_, pos) in WORDS.items():
        folder = args.out / word
        folder.mkdir(parents=True, exist_ok=True)
        vectors_path = folder / "vectors.npz"
        if args.definitions_only:
            with np.load(vectors_path, allow_pickle=False) as saved:
                kept = {key: saved[key] for key in ("usage_vectors", "usage_ids", "human_senses")}
                manifest = json.loads(saved["manifest"].item())
            usages = pd.read_csv(folder / "usages.tsv", sep="\t", keep_default_na=False)
        else:
            usages = tables[word]
            text = usages.to_csv(sep="\t", index=False)
            (folder / "usages.tsv").write_text(text, encoding="utf-8")
            data = load_from_csv(io.StringIO(text), word, delimiter="\t")
            if len(data) != len(usages) or [u.sentence for u in data.usages] != usages.sentence.tolist():
                raise ValueError(f"{word}: the usage table does not read back as written")
            embedded = embed_usages(model, data, layer=-1, max_length=256, batch_size=32, representation="word")
            kept = {"usage_vectors": embedded.embeddings.float().numpy().astype(np.float16),
                    "usage_ids": np.array([u.usage_id for u in data.usages]),
                    "human_senses": np.full(len(data), -1, np.int16)}  # no human annotation for these usages
            manifest = {"word": word, "embedding_metadata": embedded.metadata}
        definitions = read_definitions(args.definitions, word)
        formatted, definition_vectors = embed_word_definitions(model, word, definitions)
        manifest.update({"definitions": definitions.to_dict(orient="records"), "definitions_formatted": formatted,
                         "definition_settings": {"template": "{word}: {definition}", "readout": "word", "model_id": model.name,
                                                 "layer": -1, "target_markers": True}})
        np.savez_compressed(vectors_path, **kept, definition_vectors=definition_vectors.astype(np.float16),
                            manifest=np.array(json.dumps(manifest, ensure_ascii=False)))
        words.append({"word": word, "part_of_speech": pos,
                      **{f"usages_{p.replace('-', '_')}": int((usages.corpus == p).sum()) for p in PERIODS},
                      "definitions": len(formatted)})
        print(f"{word}: {len(usages)} usages, {len(formatted)} definitions", flush=True)
    pd.DataFrame(words).to_csv(args.out / "words.tsv", sep="\t", index=False)
    if not args.definitions_only:
        books.to_csv(args.out / "books.tsv", sep="\t", index=False)
    about = {
        "about": ("Each word has up to 100 usages from each of two periods of English-language fiction, from public-domain books in "
                  "[Project Gutenberg](https://www.gutenberg.org). Gutenberg does not record when a book was first published, so the "
                  "books are dated by their author: **1800-1870** holds books by authors born 1770–1815, **1880-1930** books by "
                  "authors born 1855–1890. The usages are already embedded with XL-LEXEME, SemLens’s default model."),
        "hint": ("*car* and *machine* gained new senses with motor cars, aeroplanes and machine guns. *awful* and *nice* are classic "
                 "examples of meaning change: do these books show it? *gas* means gas lighting in both periods: petrol is still rare."),
        "start_words": list(WORDS),  # few enough for a button each
        "all_label": f"All {len(WORDS)} words",
        "sidebar": f"{len(WORDS)} English words in public-domain fiction",
        "human_senses": False,
        "time_col": None,
    }
    (args.out / "about.json").write_text(json.dumps(about, indent=1, ensure_ascii=False), encoding="utf-8")
    (args.out / "SOURCE.txt").write_text(
        "Sentences from public-domain books in Project Gutenberg (https://www.gutenberg.org); books.tsv lists every book used, "
        "with its author and Gutenberg number. All authors died before 1956. Built by scripts/build_gutenberg_demo.py.\n",
        encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
