"""Where SemLens keeps files. No Streamlit import, so the launcher can use it."""
from __future__ import annotations
import os
import tempfile
from pathlib import Path

# The top folder of a repository checkout (it holds pyproject.toml); for an installed copy, site-packages.
ROOT=Path(__file__).resolve().parents[2]


def storage_folder(root=ROOT,environ=None,home=None):
    """Where saved corpora, embeddings and analyses are kept.

    ``SEMLENS_HOME`` wins when set. A checkout of the repository keeps its own
    ``.semlens`` folder, as before. An installed copy (for example through
    ``uvx``) lives inside a package directory that is not the user's to write
    to and may be discarded, so it uses ``.semlens`` in the home folder.
    """
    environ=os.environ if environ is None else environ
    if environ.get('SEMLENS_HOME'):
        return Path(environ['SEMLENS_HOME']).expanduser()
    if (Path(root)/'pyproject.toml').is_file():
        return Path(root)/'.semlens'
    return (Path.home() if home is None else Path(home))/'.semlens'


DEMO=os.environ.get('SEMLENS_DEMO','').strip()=='1'
"""The online demo (``demo/streamlit_app.py``): ready-made words, no language model, and nothing kept between visits."""
# The demo's words: SEMLENS_DEMO_DATA if set; else the DWUG words in demo/data, which are built locally and may not be
# published; else the public-domain Gutenberg words in demo/gutenberg/data, which are in the repository.
DEMO_DATA=Path(os.environ.get('SEMLENS_DEMO_DATA') or (ROOT/'demo'/'data' if (ROOT/'demo'/'data'/'words.tsv').is_file()
                                                     else ROOT/'demo'/'gutenberg'/'data'))

# The demo keeps nothing: a server's folder would be shared by every visitor, so anything
# that still writes goes to a temporary folder that no part of the demo reads back.
STORAGE=Path(tempfile.gettempdir())/'semlens-demo' if DEMO else storage_folder()
