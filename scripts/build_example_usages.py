"""Collect the built-in example: *car* in English-language fiction from Project Gutenberg, 1810-1929.

Writes ``semlens/app/data/car_usages.csv``: 40 sentences with *car* or *cars* from each of four
periods of first publication (1810-1839, 1840-1869, 1870-1899, 1900-1929), at most four
from any one book. Each sentence keeps the year its book was first published
(``published``), its title, author and Gutenberg link.

Gutenberg's catalogue gives no publication dates, so they come from Wikidata: a book is
used only when Wikidata dates its first publication, and that date falls within its
author's lifetime (give or take). Books are English or American literature (Library of
Congress classes PR and PS) tagged as fiction, by authors who died before 1956, so they are
in the public domain in the US, the UK and the EU.

    .venv/bin/python scripts/build_example_usages.py
    .venv/bin/python scripts/build_example_embeddings.py   # then embed them

Downloads are cached in .semlens/datasets/gutenberg/ (shared with
scripts/build_gutenberg_demo.py) and come from a Gutenberg mirror, as Project Gutenberg
asks of automated downloads.
"""
from __future__ import annotations
import argparse
import csv
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_gutenberg_demo import CATALOGUE, download, find_usages, lifespan  # noqa: E402

WORD, FORMS = "car", r"cars?"
PERIODS = {"1810-1839": (1810, 1839), "1840-1869": (1840, 1869), "1870-1899": (1870, 1899), "1900-1929": (1900, 1929)}
WIKIDATA = "https://query.wikidata.org/sparql"
# Earliest publication date of the Gutenberg edition, or of the work it is an edition of.
QUERY = """SELECT ?gid (MIN(?date) AS ?first) WHERE {
  VALUES ?gid { %s }
  ?item wdt:P2034 ?gid .
  { ?item wdt:P577 ?date } UNION { ?item wdt:P629 ?work . ?work wdt:P577 ?date }
} GROUP BY ?gid"""


def fiction(catalogue: Path) -> list[dict]:
    """English-language fiction in classes PR and PS by authors who died before 1956."""
    books = []
    with catalogue.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["Type"] != "Text" or row["Language"] != "en" or not re.search(r"\bP[RS]\b", row["LoCC"]):
                continue
            if "fiction" not in (row["Subjects"] + " " + row["Bookshelves"]).lower():
                continue
            author = (row["Authors"] or "").split(";")[0].strip()
            years = lifespan(author)
            if years and years[1] < 1956:
                books.append({"gutenberg_id": row["Text#"], "title": " ".join(row["Title"].split()), "author": author,
                              "born": years[0], "died": years[1]})
    return books


def first_published(ids: list[str], cache: Path) -> dict[str, int]:
    """Year of first publication from Wikidata, by Gutenberg number; cached, as the query takes a minute."""
    path = cache / "wikidata_first_published.json"
    known = json.loads(path.read_text()) if path.is_file() else {}
    missing = [i for i in ids if i not in known]
    for start in range(0, len(missing), 400):
        batch = missing[start:start + 400]
        request = urllib.request.Request(
            WIKIDATA, data=urllib.parse.urlencode({"query": QUERY % " ".join(f'"{i}"' for i in batch), "format": "json"}).encode(),
            headers={"User-Agent": "SemLens-data-build/0.1 (open-source research tool)", "Accept": "application/sparql-results+json"})
        for attempt in range(4):
            try:
                result = json.load(urllib.request.urlopen(request, timeout=120))
                break
            except urllib.error.URLError:  # the query service is sometimes briefly unavailable
                if attempt == 3:
                    raise
                time.sleep(10 * (attempt + 1))
        dated = {b["gid"]["value"]: b["first"]["value"][:4] for b in result["results"]["bindings"]}
        known.update({i: int(dated[i]) if dated.get(i, "").isdigit() else None for i in batch})
        path.write_text(json.dumps(known))
        time.sleep(1)
    return {i: known[i] for i in ids if known.get(i)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=ROOT / ".semlens" / "datasets" / "gutenberg")
    parser.add_argument("--out", type=Path, default=ROOT / "semlens" / "app" / "data" / "car_usages.csv")
    parser.add_argument("--per-period", type=int, default=40)
    parser.add_argument("--per-book", type=int, default=4)
    parser.add_argument("--books", type=int, default=150, help="books to read per period at most")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    args.cache.mkdir(parents=True, exist_ok=True)
    catalogue = args.cache / "pg_catalog.csv"
    if not catalogue.is_file():
        catalogue.write_bytes(urllib.request.urlopen(CATALOGUE, timeout=120).read())
    books = fiction(catalogue)
    years = first_published([b["gutenberg_id"] for b in books], args.cache)
    by_period = {period: [] for period in PERIODS}
    for book in books:
        year = years.get(book["gutenberg_id"])
        # A date outside the author's writing life is usually a later edition's.
        if year is None or not book["born"] + 15 <= year <= book["died"] + 5:
            continue
        for period, (first, last) in PERIODS.items():
            if first <= year <= last:
                by_period[period].append({**book, "published": year, "corpus": period})

    rng = random.Random(args.seed)
    pattern = {WORD: re.compile(r"(?<![A-Za-z])(?:" + FORMS + r")(?![A-Za-z])", re.I)}
    picked = []
    for period, candidates in by_period.items():
        rng.shuffle(candidates)
        found, read = [], 0
        for book in candidates:
            if read >= args.books:
                break
            text = download(book["gutenberg_id"], args.cache)
            if not text or len(text) < 50_000:
                continue
            read += 1
            for _, row in find_usages(text, book, pattern):
                found.append({**row, "published": book["published"]})
        rng.shuffle(found)
        per_book, chosen = {}, []
        for row in found:
            if len(chosen) >= args.per_period:
                break
            if per_book.get(row["gutenberg_id"], 0) < args.per_book:
                per_book[row["gutenberg_id"]] = per_book.get(row["gutenberg_id"], 0) + 1
                chosen.append(row)
        print(f"{period}: {len(candidates)} dated books, {read} read, {len(found)} usages found, "
              f"{len(chosen)} chosen from {len(per_book)} books", flush=True)
        picked += chosen

    columns = ["sentence", "corpus", "start", "end", "published", "title", "author", "gutenberg_id", "url"]
    table = pd.DataFrame(picked)[columns].sort_values(["corpus", "published", "author", "title", "start"], kind="stable")
    table.to_csv(args.out, index=False)
    print(f"Wrote {args.out}: {len(table)} usages from {table.gutenberg_id.nunique()} books")


if __name__ == "__main__":
    main()
