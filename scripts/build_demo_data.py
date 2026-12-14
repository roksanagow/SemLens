"""Build the online demo's data: the 37 SemEval-2020 English words, their DWUG EN usages, human senses and definitions.

For each word, writes ``demo/data/<word>/usages.tsv`` (the usages, one row per usage)
and ``demo/data/<word>/vectors.npz``: the usages' XL-LEXEME embeddings (16-bit), their
usage IDs, the human sense of each usage (DWUG's clusters, kept apart from the usage
table so that they never appear in an export before the visitor has annotated), and
the word's prepared definitions (from ``demo/definitions/<word>.tsv``) with their
embeddings. ``demo/data/words.tsv`` lists the words.

Embeddings use SemLens's defaults, as the packaged example does: XL-LEXEME, the target
word, the final layer, 256-token windows and target markers; definitions are read as
"word: definition". Run with the project's Python environment:

    .venv/bin/python scripts/build_demo_data.py                     # everything
    .venv/bin/python scripts/build_demo_data.py --definitions-only  # after editing demo/definitions

DWUG EN (Schlechtweg et al. 2021, https://zenodo.org/records/7387261) is licensed CC BY-ND 4.0,
and its record says "Republication and redistribution is prohibited". ``demo/data`` is therefore
ignored by git: do not publish it without the authors' permission.
"""
from __future__ import annotations
import argparse
import csv
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from semlens.data_loading import load_from_csv
from semlens.definitions import embed_definitions, format_definitions
from semlens.embeddings import embed_usages, load_model

MODEL = "pierluigic/xl-lexeme"
# The SemEval-2020 Task 1 English targets (Schlechtweg et al. 2020), all annotated in DWUG EN.
TARGETS = ["attack_nn", "bag_nn", "ball_nn", "bit_nn", "chairman_nn", "circle_vb", "contemplation_nn", "donkey_nn",
           "edge_nn", "face_nn", "fiction_nn", "gas_nn", "graft_nn", "head_nn", "land_nn", "lane_nn", "lass_nn",
           "multitude_nn", "ounce_nn", "part_nn", "pin_vb", "plane_nn", "player_nn", "prop_nn", "quilt_nn", "rag_nn",
           "record_nn", "relationship_nn", "risk_nn", "savage_nn", "stab_nn", "stroke_vb", "thump_nn", "tip_vb",
           "tree_nn", "twist_nn", "word_nn"]
PERIODS = {1: "1810-1860", 2: "1960-2010"}
GENRES = {"fic": "fiction", "mag": "magazine", "news": "news", "nf": "non-fiction"}
POS = {"nn": "noun", "vb": "verb"}
DEFINITION_COLUMNS = ["definition", "period", "source", "label", "suggested"]


def clean_dwug_context(text: str, start: int, end: int, word: str) -> tuple[str, int, int]:
    """Collapse runs of quotation marks (CSV escaping left in some DWUG EN files) and keep the
    target span on the target: if the offsets do not cover the word, use its nearest occurrence.
    The same cleaning as the LLcD 2026 analysis (docs/talk/llcd2026/analysis/embed_language.py)."""
    cleaned, mapping = "", []
    i = 0
    while i < len(text):
        j = i
        if text[i] == '"':
            while j < len(text) and text[j] == '"':
                j += 1
            mapping += [len(cleaned)] * (j - i)
            cleaned += '"'
            i = j
            continue
        mapping.append(len(cleaned))
        cleaned += text[i]
        i += 1
    mapping.append(len(cleaned))
    s, e = mapping[min(start, len(text))], mapping[min(end, len(text))]
    if not cleaned[s:e].lower().startswith(word[:3].lower()):
        matches = list(re.finditer(rf"\b{re.escape(word[:4])}\w*", cleaned, flags=re.IGNORECASE))
        if matches:
            best = min(matches, key=lambda m: abs(m.start() - s))
            s, e = best.start(), best.end()
    return cleaned, s, e


def usage_rows(dwug: Path, lemma: str) -> pd.DataFrame:
    word = lemma.split("_")[0]
    uses = pd.read_csv(dwug / "data" / lemma / "uses.csv", sep="\t", keep_default_na=False)
    clusters = pd.read_csv(dwug / "clusters" / "opt" / f"{lemma}.csv", sep="\t")
    sense_of = dict(zip(clusters.identifier, clusters.cluster))
    rows = []
    for u in uses.itertuples():
        start, end = map(int, str(u.indexes_target_token).split(":"))
        sentence, start, end = clean_dwug_context(u.context, start, end, word)
        rows.append({"sentence": sentence, "corpus": PERIODS[int(u.grouping)], "start": start, "end": end,
                     "date": int(u.date), "genre": GENRES.get(str(u.identifier).split("_")[0], ""),
                     "identifier": u.identifier, "_sense": int(sense_of.get(u.identifier, -1))})
    rows.sort(key=lambda r: (r["corpus"], r["date"], r["identifier"]))
    return pd.DataFrame(rows)


def read_definitions(folder: Path, word: str) -> pd.DataFrame:
    path = folder / f"{word}.tsv"
    if not path.is_file():
        return pd.DataFrame(columns=DEFINITION_COLUMNS)
    table = pd.read_csv(path, sep="\t", keep_default_na=False, dtype=str)
    missing = [c for c in DEFINITION_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    table = table[table.definition.str.strip() != ""].reset_index(drop=True)
    if table.definition.str.contains(r"[\t\n]").any():
        raise ValueError(f"{path}: a definition contains a tab or line break")
    return table[DEFINITION_COLUMNS]


def embed_word_definitions(model, word, table):
    raw = table.definition.tolist()
    formatted = format_definitions(word, raw)
    if len(formatted) != len(raw):
        raise ValueError(f"{word}: duplicate definitions; each must be different")
    vectors = embed_definitions(model, word, formatted, layer=-1, template="{word}: {definition}", readout="word",
                                max_length=256, target_markers=True) if raw else np.zeros((0, 1024), np.float32)
    return formatted, np.asarray(vectors, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dwug", type=Path, default=Path.home() / "Projects" / "LSCD_datasets" / "dwug_en",
                        help="the unpacked DWUG EN folder (with data/, clusters/ and stats/)")
    parser.add_argument("--definitions", type=Path, default=ROOT / "demo" / "definitions")
    parser.add_argument("--out", type=Path, default=ROOT / "demo" / "data")
    parser.add_argument("--definitions-only", action="store_true", help="keep the usages and their embeddings; embed the definitions again")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    stats = pd.read_csv(args.dwug / "stats" / "opt" / "stats_groupings.csv", sep="\t").set_index("lemma")
    model = load_model(MODEL, device=args.device, local_files_only=True)
    started = time.time()
    words = []
    for lemma in TARGETS:
        word, pos = lemma.split("_")
        folder = args.out / word
        folder.mkdir(parents=True, exist_ok=True)
        vectors_path = folder / "vectors.npz"
        if args.definitions_only:
            with np.load(vectors_path, allow_pickle=False) as saved:
                kept = {key: saved[key] for key in ("usage_vectors", "usage_ids", "human_senses")}
                manifest = json.loads(saved["manifest"].item())
            usages = pd.read_csv(folder / "usages.tsv", sep="\t", keep_default_na=False)
        else:
            usages = usage_rows(args.dwug, lemma)
            senses = usages.pop("_sense").to_numpy(np.int16)
            # Standard CSV quoting, which SemLens's reader undoes: many sentences begin with a quotation mark.
            text = usages.to_csv(sep="\t", index=False)
            (folder / "usages.tsv").write_text(text, encoding="utf-8")
            data = load_from_csv(io.StringIO(text), word, delimiter="\t", time_col="date")
            if len(data) != len(usages) or [u.sentence for u in data.usages] != usages.sentence.tolist():
                raise ValueError(f"{word}: the usage table does not read back as written")
            bad = [u.sentence[u.char_start:u.char_end] for u in data.usages if not u.sentence[u.char_start:u.char_end].lower().startswith(word[:3])]
            if bad:
                print(f"  {word}: {len(bad)} targets do not start with '{word[:3]}': {sorted(set(bad))[:8]}")
            embedded = embed_usages(model, data, layer=-1, max_length=256, batch_size=args.batch_size, representation="word")
            kept = {"usage_vectors": embedded.embeddings.float().numpy().astype(np.float16),
                    "usage_ids": np.array([u.usage_id for u in data.usages]), "human_senses": senses}
            manifest = {"word": word, "lemma": lemma, "embedding_metadata": embedded.metadata}
        definitions = read_definitions(args.definitions, word)
        formatted, definition_vectors = embed_word_definitions(model, word, definitions)
        manifest.update({"definitions": definitions.to_dict(orient="records"), "definitions_formatted": formatted,
                         "definition_settings": {"template": "{word}: {definition}", "readout": "word", "model_id": model.name,
                                                 "layer": -1, "target_markers": True}})
        np.savez_compressed(vectors_path, **kept, definition_vectors=definition_vectors.astype(np.float16),
                            manifest=np.array(json.dumps(manifest, ensure_ascii=False)))
        row = stats.loc[lemma]
        senses = kept["human_senses"]
        words.append({"word": word, "lemma": lemma, "part_of_speech": POS[pos],
                      "usages_1810_1860": int((usages.corpus == PERIODS[1]).sum()),
                      "usages_1960_2010": int((usages.corpus == PERIODS[2]).sum()),
                      "human_senses": int(len(set(senses[senses >= 0].tolist()))), "definitions": len(formatted),
                      "change_graded": float(row.change_graded), "change_binary": int(row.change_binary)})
        print(f"{word}: {len(usages)} usages, {words[-1]['human_senses']} human senses, {len(formatted)} definitions "
              f"({time.time() - started:.0f}s)", flush=True)
    pd.DataFrame(words).to_csv(args.out / "words.tsv", sep="\t", index=False)
    (args.out / "SOURCE.txt").write_text(
        "DWUG EN: Diachronic Word Usage Graphs for English, version 2.0.1. Dominik Schlechtweg, Nina Tahmasebi, Simon Hengchen, "
        "Haim Dubossarsky, Barbara McGillivray. 2021. DWUG: A large Resource of Diachronic Word Usage Graphs in Four Languages. "
        "EMNLP 2021. https://zenodo.org/records/7387261\n"
        "Licence: CC BY-ND 4.0. The record says: Republication and redistribution is prohibited.\n"
        "Do not publish this folder without the authors' permission.\n", encoding="utf-8")
    print(f"Wrote {args.out}: {len(words)} words in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
