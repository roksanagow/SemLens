# Five words in public-domain fiction

A small dataset for the online demo and tutorials: *car*, *machine*, *gas*, *awful* and *nice* in English-language fiction from [Project Gutenberg](https://www.gutenberg.org), with up to 100 usages per word in each of two periods.

| Period | Books by authors born | Why these words |
|---|---|---|
| 1800-1870 | 1770–1815 | before motor cars and petrol |
| 1880-1930 | 1855–1890 | *car* and *machine* gain motoring and military senses |

*awful* (from awe-inspiring towards very bad, and an intensifier) and *nice* (from precise or fastidious towards pleasant) are classic examples of meaning change; in these books the shift is small. *gas* means gas lighting in both periods (petrol is still rare before 1930), so it serves as a stable word.

Gutenberg does not record first publication dates, so books are dated by their author's birth year. All the authors died before 1956, so the books are in the public domain in the US, UK and EU. `data/books.tsv` lists every book used, with its author and Gutenberg number.

There are no human sense annotations for these usages, so the demo leaves out its comparison with annotators.

## Files

- `definitions/<word>.tsv`: definitions from Wiktionary (CC BY-SA 4.0), plus a few marked `Written for SemLens`. The columns are as in [demo/definitions](../definitions/README.md). `gas.tsv` starts from the DWUG demo's, with different definitions ticked. Some wordings for *awful* and *nice* were rewritten because Wiktionary's own drew almost every usage to one sense; the originals are still listed, unticked.
- `data/`: what the demo reads, written by `scripts/build_gutenberg_demo.py`.
  - `<word>/usages.tsv` and `<word>/vectors.npz`: the usages and their XL-LEXEME embeddings, with the definitions' embeddings.
  - `words.tsv`, `about.json` (the demo's wording), `books.tsv`, `SOURCE.txt`.

## Rebuilding

```bash
.venv/bin/python scripts/build_gutenberg_demo.py                     # download, sample, embed (needs the model)
.venv/bin/python scripts/build_gutenberg_demo.py --definitions-only  # after editing definitions/
SEMLENS_DEMO_DATA=demo/gutenberg/data streamlit run demo/streamlit_app.py
```

Without `SEMLENS_DEMO_DATA`, the demo opens the DWUG words in `demo/data` if they have been built, and these words otherwise.
