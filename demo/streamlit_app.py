"""SemLens online demo: the entry point for Streamlit Community Cloud (or any Streamlit host).

Switches on demo mode (ready-made words, no language model, nothing kept between visits)
and runs the ordinary app. Locally:

    streamlit run demo/streamlit_app.py

The words and their embeddings are read from ``demo/data`` (made by
``scripts/build_demo_data.py``), or from the folder named by ``SEMLENS_DEMO_DATA``.
"""
import os
import runpy
from pathlib import Path

# Before anything from the app is imported: its modules read the switch when they load.
os.environ['SEMLENS_DEMO'] = '1'
runpy.run_path(str(Path(__file__).resolve().parents[1] / 'semlens' / 'app' / 'app.py'), run_name='__main__')
