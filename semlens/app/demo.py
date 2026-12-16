"""The online demo: a few words with their usages, embeddings and definitions prepared, ready to explore.

Everything a visitor needs is prepared in a data folder (``semlens.app.paths.DEMO_DATA``): the usages,
their XL-LEXEME embeddings, the human senses of each usage where there are any, and a set of
prepared definitions for each word with their embeddings. Two builders write it:
``scripts/build_demo_data.py`` (the 37 SemEval-2020 English words with their DWUG EN usages and
human senses, which may not be published) and ``scripts/build_gutenberg_demo.py`` (five words in
public-domain fiction, with no human senses). The folder's ``about.json`` gives the demo's wording;
without one, the wording is DWUG's. No language model runs, and nothing is kept between visits:
annotations leave only as a downloaded file. The demo is switched on by ``SEMLENS_DEMO=1``, which
``demo/streamlit_app.py`` sets.
"""
from __future__ import annotations
import io
import json
import numpy as np
import pandas as pd
import streamlit as st
import torch
from semlens.app.paths import DEMO_DATA
from semlens.app.annotation_store import get_annotations, get_sense_classes
from semlens.app.state import set_data, reset_downstream_of
from semlens.data_loading import load_from_csv
from semlens.embeddings import embedded_usages_from_precomputed
from semlens.spaces import project_to_definition_space

INSTALL_URL = 'https://roksanagoworek.com/SemLens/#start'
REPOSITORY_URL = 'https://github.com/roksanagow/SemLens'
DWUG_URL = 'https://zenodo.org/records/7387261'
PERIODS = ('1810-1860', '1960-2010')
ABOUT_DATA = ('Each word has about 100 usages from each of two periods of American English, 1810–1860 and 1960–2010, '
              'from the Clean Corpus of Historical American English. They are the usages that people annotated for '
              '[SemEval-2020 Task 1](https://aclanthology.org/2020.semeval-1.1/) and the '
              f'[DWUG EN]({DWUG_URL}) dataset (Schlechtweg et al., 2021), already embedded with XL-LEXEME, SemLens’s default model.')
NOTHING_KEPT = ('Nothing you do here is kept after you close the page. To keep your annotations, download them under '
                '**Review and export annotations** in Annotation; you can load that file again later.')
# The first thing a visitor reads: a pop-up over the start page, shown once per visit.
DISCLAIMER = ('A few words are prepared in advance, so that you can try SemLens without installing anything. '
              'To use it on your own texts, with other language models or your own definitions, or to discover related words, '
              'install it on your computer. It is free.')
INSTALLED_ONLY = ('Your own texts, other models, your own definitions and **Discover related words** are in the installed '
                  f'version, which runs on your computer: [how to install SemLens]({INSTALL_URL}).')


DWUG_ABOUT = {
    'about': ABOUT_DATA,
    'hint': 'Not sure where to start? The annotators found that *plane*, *record* and *graft* each gained a sense between the periods, '
            'while *tree* and *chairman* kept a single sense.',
    'start_words': ['plane', 'record', 'graft'],
    'all_label': 'All 37 words',
    'sidebar': '37 English words, ready to explore',
    'human_senses': True,
    'time_col': 'date',
}
POS_ABBREVIATIONS = {'noun': 'n.', 'verb': 'v.', 'adjective': 'adj.', 'adverb': 'adv.'}


def available():
    return (DEMO_DATA/'words.tsv').is_file()


@st.cache_data(show_spinner=False)
def about() -> dict:
    """The demo's wording for its data: the folder's about.json, or DWUG's wording when there is none."""
    path = DEMO_DATA/'about.json'
    return {**DWUG_ABOUT, **(json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {})}


@st.cache_data(show_spinner=False)
def demo_words() -> pd.DataFrame:
    return pd.read_csv(DEMO_DATA/'words.tsv', sep='\t')


@st.cache_resource(show_spinner=False, max_entries=64)
def _word_pack(word):
    """A word's prepared files, read once for every visitor. Read-only: callers copy what they change."""
    folder = DEMO_DATA/word
    with np.load(folder/'vectors.npz', allow_pickle=False) as saved:
        pack = {key: saved[key] for key in ('usage_vectors', 'usage_ids', 'human_senses', 'definition_vectors')}
        pack['manifest'] = json.loads(saved['manifest'].item())
    pack['usages'] = (folder/'usages.tsv').read_text(encoding='utf-8')
    pack['usage_ids'] = pack['usage_ids'].tolist()
    return pack


def loaded_word():
    """The demo word that is open, or None."""
    data = st.session_state.get('target_word_data')
    return data.word if data is not None and data.word in set(demo_words().word) else None


def load_word(word):
    """Open a word: its usages, already embedded. Definitions are chosen in Definitions."""
    pack = _word_pack(word)
    data = load_from_csv(io.StringIO(pack['usages']), word, delimiter='\t', time_col=about().get('time_col'))
    if [u.usage_id for u in data.usages] != pack['usage_ids']:
        raise ValueError('The demo data does not match its usages: build it again with scripts/build_demo_data.py.')
    vectors = torch.from_numpy(pack['usage_vectors'].astype(np.float32))
    metadata = {**pack['manifest']['embedding_metadata'], 'stored_precision': 'float16'}
    set_data(data, embedded_usages_from_precomputed(data, vectors, metadata=metadata), source='model')
    st.session_state.source_texts = {}
    st.session_state.saved_cache_path = None
    st.session_state.pop('_corpus_stats', None)
    st.session_state.chronological = True
    st.session_state.pop('_demo_definition_choice', None)


def human_senses():
    """The human sense of each loaded usage (DWUG's clusters; -1 where the annotators did not agree on one), or None without any."""
    word = loaded_word()
    return None if word is None or not about().get('human_senses') else _word_pack(word)['human_senses']


def prepared_definitions(word) -> pd.DataFrame:
    rows = _word_pack(word)['manifest'].get('definitions', [])
    return pd.DataFrame(rows, columns=['definition', 'period', 'source', 'label', 'suggested'])


# --- Choose a word --------------------------------------------------------------------------------------

def _download_annotations_button(key):
    from semlens.app.ui_annotations import annotation_table
    from semlens.app.annotation_store import get_options
    data = st.session_state.target_word_data
    table = annotation_table(data, get_annotations(), get_options(), get_sense_classes())
    table = table[table.sense != '']
    st.download_button('Download the annotations', data=table.to_csv(index=False), file_name=f'{data.word}_annotations.csv',
                       mime='text/csv', icon=':material/download:', key=key, on_click=mark_downloaded)


def _open(word):
    st.session_state.pop('_demo_switch_pending', None)
    load_word(word)
    st.session_state.workspace = 'Explore'
    st.session_state.setdefault('_load_notices', []).append(
        ('success', f'Opened “{word}”: {len(st.session_state.target_word_data):,} usages from two periods, already embedded. '
                    'Each point below is one usage: hover it to read the sentence.'))


def _request(word):
    """Open a word, unless that would replace annotations: then ask first, offering the download."""
    current = loaded_word()
    if current and current != word and get_annotations():
        st.session_state['_demo_switch_pending'] = word
        return
    _open(word)


def render_switch_question():
    word = st.session_state.get('_demo_switch_pending')
    if not word or loaded_word() is None:
        return
    with st.container(border=True, key='demo_switch'):
        st.warning(f'Opening “{word}” replaces your annotations of “{loaded_word()}” ({len(get_annotations()):,} usages). '
                   'The demo keeps nothing, so download them first if you want them.', icon=':material/warning:')
        with st.container(horizontal=True):
            _download_annotations_button('demo_switch_download')
            st.button(f'Open “{word}”', type='primary', on_click=_open, args=(word,), key='demo_switch_open')
            st.button('Cancel', on_click=lambda: st.session_state.pop('_demo_switch_pending', None), key='demo_switch_cancel')


def _word_label(row):
    return f'{row.word} ({POS_ABBREVIATIONS.get(row.part_of_speech, row.part_of_speech)})'


def render_choose_word():
    """The demo's first workspace, in place of Data & Model."""
    from semlens.app.ui_data import _loaded_summary, _review_occurrences
    st.header('Choose a word')
    if not available():
        st.error('The demo data is missing: build it with `scripts/build_gutenberg_demo.py` or `scripts/build_demo_data.py`.')
        return
    st.markdown(about()['about'])
    words = demo_words()
    labels = {row.word: _word_label(row) for row in words.itertuples()}
    current = loaded_word()
    st.session_state.setdefault('_demo_word_choice', current)
    choice = st.pills('Words', list(labels), format_func=labels.get, key='_demo_word_choice', label_visibility='collapsed')
    shown = [POS_ABBREVIATIONS[p] + ' ' + p for p in POS_ABBREVIATIONS if p in set(words.part_of_speech)]
    st.caption(', '.join(shown) + '. ' + about()['hint'])
    with st.container(horizontal=True, vertical_alignment='center'):
        st.button(f'Open “{choice}”' if choice else 'Open the word', type='primary', icon=':material/play_arrow:', disabled=not choice,
                  on_click=_request, args=(choice,), key='demo_open_word')
        if choice and choice == current:
            st.caption('This word is open: see Explore.')
    render_switch_question()
    _loaded_summary()
    if st.session_state.target_word_data is not None:
        with st.expander('Read the usages (concordance)'):
            _review_occurrences(st.session_state.target_word_data)
    st.caption(INSTALLED_ONLY)


# --- Start page --------------------------------------------------------------------------------------

def _start_with(word):
    from semlens.app.guidance import close_start_page
    close_start_page()
    st.session_state.section = 'Analyse a word'
    if word:
        st.session_state['_demo_word_choice'] = word
        _open(word)
    else:
        st.session_state.workspace = 'Data & Model'


def _notice_seen():
    st.session_state['_demo_notice_seen'] = True


@st.dialog('This is only a demo', width='medium', on_dismiss=_notice_seen)
def _demo_notice():
    st.write(DISCLAIMER)
    with st.container(horizontal=True):
        if st.button('Try the demo', type='primary', icon=':material/play_arrow:', key='demo_notice_close'):
            _notice_seen()
            st.rerun()
        st.link_button('How to install SemLens', INSTALL_URL, icon=':material/download:')


def render_demo_start_page():
    from semlens.app.guidance import ABOUT
    if not st.session_state.get('_demo_notice_seen'):
        _demo_notice()
    st.title('SemLens: try it online')
    st.write(ABOUT)
    if not available():
        st.error('The demo data is missing: build it with `scripts/build_gutenberg_demo.py` or `scripts/build_demo_data.py`.')
        return
    st.markdown(about()['about'])
    start = about()['start_words']
    with st.container(border=True, key='demo_start'):
        st.markdown('#### Start with a word')
        st.caption('Each opens in Explore, with both periods in one map.')
        with st.container(horizontal=True):
            for word in start:
                st.button(word, on_click=_start_with, args=(word,), key=f'demo_start_{word}', type='primary' if word == start[0] else 'secondary')
            # A link to the full list, unless every word already has its button.
            if len(start) < len(demo_words()):
                st.button(about()['all_label'], icon=':material/list:', on_click=_start_with, args=(None,), key='demo_start_all', type='tertiary')
    st.caption(NOTHING_KEPT)


# --- Sidebar ----------------------------------------------------------------------------------------

def render_demo_sidebar_note():
    st.caption(f'**Online demo**: {about()["sidebar"]}. '
               f'[Install SemLens]({INSTALL_URL}) for your own texts and for Discover related words.')


# --- Definitions ------------------------------------------------------------------------------------

def _apply_definitions(word, chosen):
    pack = _word_pack(word)
    table = prepared_definitions(word)
    formatted = pack['manifest']['definitions_formatted']
    vectors = torch.from_numpy(pack['definition_vectors'][chosen].astype(np.float32))
    reset_downstream_of('definitions')
    st.session_state.definitions_raw = [table.definition[i] for i in chosen]
    st.session_state.definitions_formatted = [formatted[i] for i in chosen]
    st.session_state.definition_embeddings = vectors
    st.session_state.def_space_all = project_to_definition_space(st.session_state.embedded_usages.embeddings, vectors)
    st.session_state.definition_settings = dict(pack['manifest']['definition_settings'])
    # Open the map on its two busiest definitions (those most usages are nearest to), not simply the first two,
    # which for many words are near-synonyms. The axis selectors of ui_explore.render_plot start from these.
    if len(chosen) >= 2:
        nearest = st.session_state.def_space_all.argmin(dim=1).numpy()
        counts = np.bincount(nearest, minlength=len(chosen))
        st.session_state['defs_axes_default'] = tuple(sorted(np.argsort(-counts, kind='stable')[:2].tolist()))
        st.session_state.pop('defs_x', None)
        st.session_state.pop('defs_y', None)


def render_prepared_definitions():
    """The demo's definition source: tick prepared definitions, then create the map. Returns the ticked definitions."""
    word = loaded_word()
    if word is None:
        st.info('Open a word in Choose a word first.')
        return []
    table = prepared_definitions(word)
    if table.empty:
        st.info(f'No definitions are prepared for “{word}” yet.')
        return []
    # Ticked to start with: the definitions of the map in use, or else the suggested ones. The editor keeps changes.
    in_use = set(st.session_state.definitions_raw or []) if st.session_state.def_space_all is not None else set()
    ticked = [d in in_use for d in table.definition] if in_use else [str(s).lower() in {'1', 'yes', 'true'} for s in table.suggested]
    shown = pd.DataFrame({'Use': ticked, 'Definition': table.definition, 'Label': table.label.fillna(''),
                          'Period': table.period, 'Source': table.source})
    st.caption(f'{len(table)} definitions of “{word}”, current and historical, from Wiktionary and a few written for SemLens. Some are ticked to start with: '
               'together they cover the senses found in these usages. Tick others, or untick some, then create the map again.')
    edited = st.data_editor(shown, hide_index=True, width='stretch', disabled=['Definition', 'Label', 'Period', 'Source'],
                            column_config={'Use': st.column_config.CheckboxColumn('Use', width='small'),
                                           'Definition': st.column_config.TextColumn('Definition', width='large'),
                                           'Label': st.column_config.TextColumn('Label', width='small',
                                                                                help='Usage labels from the dictionary, such as horticulture or obsolete. '
                                                                                     'They are not part of the definition the model reads.'),
                                           'Period': st.column_config.TextColumn('Period', width='small',
                                                                                 help='Current: in use today. Historical: dated, archaic or obsolete today, '
                                                                                      'though perhaps common in 1810–1860.')},
                            key=f'_demo_definitions_{word}_{st.session_state.data_revision}')
    chosen = [i for i, use in enumerate(edited['Use']) if use]
    raw = [table.definition[i] for i in chosen]
    st.caption('In the installed version you can also write your own definitions, or fetch them from Wiktionary in several languages.')
    if st.button('Create the definitions map', type='primary', disabled=not chosen,
                 help='The definitions map (definition space) places every usage by its similarity to each definition: which sense is it nearest?'):
        _apply_definitions(word, chosen)
        st.success(f'Created {len(chosen)} definition dimensions.')
    return raw


# --- Compare with the human annotators ----------------------------------------------------------------

def _plain(text):
    """Text shown as itself in Markdown: no HTML, formatting or formulas."""
    import html, re
    return re.sub(r'([\\`*_{}\[\]()#+\-!|$~>])', r'\\\1', html.escape(text, quote=False))


def _context(sentence, start, end, width=70):
    """The sentence around the word, with the word in bold."""
    left, right = sentence[max(0, start - width):start], sentence[end:end + width]
    return (('…' if start > width else '') + _plain(left) + '**' + _plain(sentence[start:end]) + '**' + _plain(right)
            + ('…' if end + width < len(sentence) else ''))


def _cluster_name(k):
    return 'no agreed sense' if k < 0 else f'cluster {k + 1}'


def render_human_comparison(data, annotations):
    """The visitor's senses beside the DWUG annotators' sense clusters, for the usages both have labelled."""
    from scipy.spatial.distance import jensenshannon
    from sklearn.metrics import adjusted_rand_score
    from semlens.annotations import normalise_annotations
    senses = human_senses()
    if senses is None or len(senses) != len(data):
        return
    with st.expander('Compare with the human annotators', key='demo_compare', on_change='rerun', icon=':material/groups:') as panel:
        if not panel.open:
            return
        st.session_state['_demo_compared'] = True
        word = data.word
        corpora = np.array([u.corpus for u in data.usages])
        st.caption('For DWUG, people rated how related pairs of these usages are; the usages were then clustered by those ratings '
                   f'(Schlechtweg et al., 2021, [DWUG EN]({DWUG_URL})). The clusters have numbers, not names: read their usages to name them.')
        clusters = sorted(k for k in set(senses.tolist()) if k >= 0)
        counts = pd.DataFrame({period: [int(((senses == k) & (corpora == period)).sum()) for k in clusters] for period in PERIODS},
                              index=[_cluster_name(k) for k in clusters])
        counts = counts[counts.sum(axis=1) >= 3]
        early, late = (np.array([((senses == k) & (corpora == p)).sum() for k in clusters], float) for p in PERIODS)
        graded = float(jensenshannon(early / early.sum(), late / late.sum(), base=2)) if early.sum() and late.sum() else float('nan')
        # Described, not DWUG's binary change label: clusters with 3+ usages in one period and at most 1 in the other.
        only_late = [str(k + 1) for k, a, b in zip(clusters, early, late) if a <= 1 and b >= 3]
        only_early = [str(k + 1) for k, a, b in zip(clusters, early, late) if a >= 3 and b <= 1]
        one_period = ' '.join(f'Almost only in {period}: cluster{"s" if len(ks) > 1 else ""} {", ".join(ks)}.'
                              for period, ks in ((PERIODS[0], only_early), (PERIODS[1], only_late)) if ks)
        st.markdown(f'**The annotators’ senses of “{word}”.** Graded change **{graded:.2f}**: the Jensen–Shannon distance between the two periods’ '
                    'sense frequencies, from 0 (the same senses, equally often) to 1 (no sense in common). '
                    + (one_period or 'Every cluster occurs in both periods.'))
        left, right = st.columns([2, 3])
        with left:
            st.dataframe(counts, width='stretch')
            small = len(clusters) - len(counts)
            if small:
                st.caption(f'Not shown: {small} cluster(s) with fewer than 3 usages.')
        with right:
            shown = [k for k in clusters if _cluster_name(k) in counts.index]
            chosen = st.selectbox('Read the usages of', shown, format_func=_cluster_name, key='demo_compare_cluster') if shown else None
            # Up to three usages from each period, so a cluster's change shows.
            examples = [] if chosen is None else [i for p in PERIODS for i in np.flatnonzero((senses == chosen) & (corpora == p))[:3]]
            for i in examples:
                u = data.usages[i]
                st.markdown(f':gray[{u.corpus}] ' + _context(u.sentence, u.char_start, u.char_end))
        st.divider()
        mine = normalise_annotations(annotations)
        both = [i for i in mine if 0 <= i < len(senses) and senses[i] >= 0]
        if not both:
            st.info('Annotate some usages in the map above, then come back: your senses will be set beside the annotators’ clusters.')
            return
        own = [next(iter(mine[i])) for i in both]
        table = pd.crosstab(pd.Series(own, name='Your sense'), pd.Series([_cluster_name(senses[i]) for i in both], name='Annotators'))
        st.markdown(f'**Your senses and theirs**, on the {len(both):,} usages you annotated that have an agreed cluster'
                    + (' (for usages with several senses, the first counts)' if any(len(mine[i]) > 1 for i in both) else '') + '.')
        st.dataframe(table, width='stretch')
        if len(set(own)) == 1:
            st.markdown('You gave all of these usages the same sense, so there is no grouping to compare yet: give some of them another sense.')
        elif len(set(senses[both].tolist())) > 1 or len(set(own)) > 1:
            ari = adjusted_rand_score(senses[both], own)
            st.markdown(f'Agreement (adjusted Rand index): **{ari:.2f}**. 1 means you grouped these usages exactly as the annotators did; '
                        '0 means no more alike than chance. Different names do not matter, only the grouping.')
        st.caption('Disagreement is not an error: the annotators saw pairs of usages, not definitions, and a sense can be split more finely or coarsely.')


# --- Tour -----------------------------------------------------------------------------------------------

TOUR = (
    ('word', 'Open a word', 'In **Choose a word**, pick a word and open it.'),
    ('legend', 'Hide a period', 'In **Explore**, click a period in the map’s legend to hide its usages; click it again to show them.'),
    ('scores', 'Read the change scores', 'Open the **Scores** tab in **Explore**: how far apart are the two periods?'),
    ('pair', 'Read the sentences behind a score', 'Open **Compare two corpora** in **Explore**.'),
    ('definitions', 'Create the definitions map', 'In **Definitions**, click **Create the definitions map**.'),
    ('own_definitions', 'Choose other definitions', 'Tick a historical definition or untick one, then create the map again.'),
    ('senses', 'Name two senses', 'In **Annotation**, type a sense under **New sense** and add it; then add a second.'),
    ('annotate', 'Annotate 20 usages', 'Choose a sense, then click points on the map, or drag around a group.'),
    ('blind', 'Try blind annotation', 'Switch on **Blind annotation**: the periods are hidden while you annotate.'),
    ('compare', 'Compare with the annotators', 'Open **Compare with the human annotators**, under the annotation map.'),
    ('download', 'Download your annotations', 'Under **Review and export annotations**: the demo keeps nothing.'),
)


def mark_downloaded():
    st.session_state['_demo_downloaded'] = True


def _tour_reached():
    from semlens.app.components.corpus_visibility import hidden_corpora
    from semlens.annotations import normalise_annotations
    data = st.session_state.get('target_word_data')
    word = loaded_word()
    if data is None or word is None:
        return set()
    reached = {'word'}
    if hidden_corpora(data.corpus_labels):
        reached.add('legend')
    view = str(st.session_state.get('explore_view') or '')
    if view == 'Scores':
        reached.add('scores')
    if view.startswith('Compare two'):
        reached.add('pair')
    if st.session_state.get('def_space_all') is not None:
        reached.add('definitions')
        table = prepared_definitions(word)
        suggested = set(table.definition[table.suggested.fillna('').astype(str).str.lower().isin(['1', 'yes', 'true'])])
        if set(st.session_state.get('definitions_raw') or []) != suggested:
            reached.add('own_definitions')
    if len(get_sense_classes()) >= 2:
        reached.add('senses')
    if len(normalise_annotations(get_annotations())) >= 20:
        reached.add('annotate')
    for key, flag in (('blind', 'blind_annotation'), ('compare', '_demo_compared'), ('download', '_demo_downloaded')):
        if st.session_state.get(flag):
            reached.add(key)
    return reached


def render_tour(slot):
    """The checklist in the sidebar. Steps tick themselves off and stay ticked; call at the end of a run."""
    done = st.session_state.setdefault('_demo_tour_done', set())
    done |= _tour_reached()
    steps = [step for step in TOUR if step[0] != 'compare' or about().get('human_senses')]
    finished = sum(key in done for key, _, _ in steps)
    upcoming = next((step for step in steps if step[0] not in done), None)
    with slot.container(key='demo_tour'):
        with st.expander(f'Tour: {finished} of {len(steps)} done', expanded=True, icon=':material/checklist:'):
            st.progress(finished / len(steps))
            lines = []
            for key, title, hint in steps:
                if key in done:
                    lines.append(f':green[:material/check_circle:] {title}')
                elif upcoming and key == upcoming[0]:
                    lines.append(f':material/arrow_forward: **{title}**')
                else:
                    lines.append(f':gray[:material/radio_button_unchecked:] {title}')
            st.markdown('  \n'.join(lines))
            if upcoming:
                st.caption(upcoming[2])
            else:
                st.success(f'You have tried the main parts of SemLens. [Install it]({INSTALL_URL}) to explore your own texts, '
                           'with your own definitions and Discover related words.', icon=':material/celebration:')
