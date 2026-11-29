import math

import pytest

from semlens.context_words import compare_contexts, context_terms
from semlens.data_loading import occurrence_pattern
from semlens.metrics import calculate_amd
from tests.test_app import seeded_app, widget, open_tab, pair_tables


def test_tfidf_contrast_discounts_shared_words_and_uses_context_shares():
    a = [f'common bubble housing market {i}' for i in range(3)]
    b = [f'common bubble support network {i}' for i in range(6)]
    result = compare_contexts(a, b, 'bubble').table.set_index('term')
    assert 'common' not in result.index and 'bubble' not in result.index
    assert result.loc['housing', 'difference'] == pytest.approx(math.log(10 / 4) + 1)
    assert result.loc['support', 'difference'] == pytest.approx(-(math.log(10 / 7) + 1))
    assert result.loc['housing', 'count_a'] == 3
    assert result.loc['support', 'count_b'] == 6
    assert 'housing market' in result.index
    # One occurrence per context: repeating a term does not give it more weight.
    repeated = compare_contexts([s.replace('housing', 'housing housing housing') for s in a], b, 'bubble').table.set_index('term')
    assert repeated.loc['housing', 'difference'] == pytest.approx(result.loc['housing', 'difference'])


def test_contexts_deduplicate_and_terms_need_repeated_support_on_favoured_side():
    result = compare_contexts(['bubble rare'] * 10, ['bubble other one', 'bubble other two'], 'bubble')
    assert len(result.contexts_a) == 1
    assert 'rare' not in result.table.term.tolist()
    assert 'other' in result.table.term.tolist()
    assert compare_contexts(['bubble'], ['bubble'], 'bubble').table.empty
    assert compare_contexts([], ['bubble'], 'bubble').table.empty


def test_context_terms_preserve_language_and_phrase_boundaries():
    target = occurrence_pattern('bubble', ['bubbl*'])
    terms = context_terms('Housing BUBBLES market. Élèves réfléchissent; neue Wörter.', target=target)
    assert 'bubbles' not in terms and 'housing market' not in terms
    assert 'market élèves' not in terms and 'réfléchissent neue' not in terms
    assert 'élèves réfléchissent' in terms and 'neue wörter' in terms
    assert 'new york' not in context_terms('new a york', target=target)
    assert 'housing market' not in context_terms('housing and market', target=target, stop_words={'and'})


def annotated_comparison():
    at, data = seeded_app(3)
    at.session_state['_annotation_store'] = {
        'annotations': {0: {'finance': 1, 'social': None}, 2: {'finance': 4},
                        4: {'finance': None}, 6: {'finance': 2}, 8: {'social': None}},
        'sense_classes': ['finance', 'social'], 'active_sense_class': 'finance', 'history': []}
    widget(at, 'button_group', 'Workspace').set_value('Explore').run()
    open_tab(at, 'Compare two corpora')
    return at, data


def keep_pairs_open(at, view=None):
    at.session_state['full_pairs'] = True
    at.session_state['explore_view'] = 'Compare two corpora'
    if view:
        at.session_state['full_pairs_view'] = view
    at.run()
    assert not at.exception


def test_sense_filter_updates_scores_and_both_evidence_views_without_changing_data():
    at, data = annotated_comparison()
    assert widget(at, 'selectbox', 'Usages to compare').value is None
    widget(at, 'selectbox', 'Usages to compare').set_value('finance').run()
    assert not at.exception
    vectors = at.session_state['embedded_usages'].embeddings
    assert float(next(m.value for m in at.metric if m.label == 'AMD')) == pytest.approx(
        calculate_amd(vectors[[0, 2]], vectors[[4, 6]]), rel=.01)
    keep_pairs_open(at)
    assert len(pair_tables(at)) == 2
    for table in pair_tables(at):
        assert 'example 1.' not in table and 'example 5.' not in table
    keep_pairs_open(at, 'Closest usages to a chosen sentence')
    assert widget(at, 'selectbox', 'Sentence').value in {0, 2, 4, 6}
    evidence = '\n'.join(el.proto.body for el in at.get('html'))
    assert 'example 8.' not in evidence  # third corpus has no finance annotations
    assert len(at.session_state['target_word_data']) == len(data)
    assert len(at.session_state['_annotation_store']['annotations']) == 5
    widget(at, 'selectbox', 'Usages to compare').set_value('social').run()
    assert not at.exception
    assert any('at least one annotated usage' in note.value for note in at.info)
    assert not at.metric


def test_filter_is_absent_without_annotations_and_works_in_definition_space():
    at, _ = seeded_app(2)
    widget(at, 'button_group', 'Workspace').set_value('Explore').run()
    open_tab(at, 'Compare two corpora')
    assert not any(w.label == 'Usages to compare' for w in at.selectbox)
    at, _ = annotated_comparison()
    widget(at, 'button_group', 'Workspace').set_value('Definitions').run()
    widget(at, 'selectbox', 'Usages to compare').set_value('finance').run()
    assert not at.exception
    space = at.session_state['def_space_all']
    assert float(next(m.value for m in at.metric if m.label == 'AMD')) == pytest.approx(
        calculate_amd(space[[0, 2]], space[[4, 6]]), rel=.01)


def test_context_summary_respects_sense_and_handles_no_terms():
    at, _ = annotated_comparison()
    keep_pairs_open(at, 'Characteristic context words')
    assert any('No contrasting terms' in note.value for note in at.info)
    assert not at.exception


def test_context_table_uses_filtered_contexts_and_resets_a_removed_sense():
    at, data = annotated_comparison()
    for i, usage in enumerate(data.usages):
        usage.sentence = f'The bank {"housing market" if i < 4 else "support network"} example {i}.'
    widget(at, 'selectbox', 'Usages to compare').set_value('finance').run()
    keep_pairs_open(at, 'Characteristic context words')
    table = next(t.value for t in at.dataframe if 'Word or phrase' in t.value)
    assert {'housing', 'housing market', 'market', 'support', 'support network', 'network'} <= set(table['Word or phrase'])
    assert not {'the', 'example', 'bank'} & set(table['Word or phrase'])
    assert table.loc[table['Word or phrase'] == 'housing', 'Contexts in corpus_0'].iloc[0] == 2
    assert table.loc[table['Word or phrase'] == 'support', 'Contexts in corpus_1'].iloc[0] == 2
    assert widget(at, 'checkbox', 'Ignore common English words').value
    store = at.session_state['_annotation_store']
    store['annotations'] = {0: {'social': None}, 4: {'social': None}}
    at.session_state['_annotation_store'] = store
    at.run()
    assert not at.exception
    assert widget(at, 'selectbox', 'Usages to compare').value is None


def test_sense_filter_keeps_original_annotation_indices_in_word_views():
    from tests.test_annotation_modes_and_time import word_app
    at, _ = word_app(group_by='word', corpora_shown=['new'], annotations={4: 'finance', 6: 'finance', 0: 'literal'})
    widget(at, 'button_group', 'Workspace').set_value('Explore').run()
    open_tab(at, 'Compare two words')
    widget(at, 'selectbox', 'Usages to compare').set_value('finance').run()
    assert not at.exception
    # The selected new-corpus usages map to local view indices, not positions 4 and 6.
    assert any('Annotated with “finance”' in note.value for note in at.caption)
    vectors = at.session_state['embedded_usages'].embeddings
    assert float(next(m.value for m in at.metric if m.label == 'AMD')) == pytest.approx(
        calculate_amd(vectors[[4]], vectors[[6]]), rel=.01)

