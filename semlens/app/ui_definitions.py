"""Definition inputs and optional diagnostics around the shared corpus views."""
from __future__ import annotations
import json
import hashlib
import html
import textwrap
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from semlens.definitions import format_definitions,fetch_wiktionary_entries,embed_definitions,definition_inputs,strip_target_marks
from semlens.spaces import project_to_definition_space
from semlens.embeddings import mark_target
from semlens.app.common import get_model
from semlens.app.paths import DEMO
from semlens.app.costs import model_is_downloaded
from semlens.app.state import reset_downstream_of
from semlens.app.ui_explore import render_plot,render_comparison,render_definition_distribution
from semlens.app.grouping import current_view,render_grouping_controls,words_active
from semlens.app.presentation import plot_chart,readable_table
import pandas as pd


def _definition_editor_key(origin):
    return 'definition_draft_'+hashlib.sha256(json.dumps(origin).encode()).hexdigest()


def _remember_definition_draft(key):
    # Keep drafts outside widget state so navigating away does not discard edits.
    st.session_state.setdefault('_definition_drafts',{})[key]=st.session_state[key]


def _flag_pos_change(origin_key):
    st.session_state[f'_pos_changed_{origin_key}']=True


def _edit_definitions(origin,definitions=None,*,replace=False):
    key=_definition_editor_key(origin)
    drafts=st.session_state.setdefault('_definition_drafts',{})
    if replace or key not in drafts:
        if definitions is None:
            return []
        drafts[key]='\n'.join(definitions)
        st.session_state[key]=drafts[key]
    if key not in st.session_state:
        st.session_state[key]=drafts[key]
    text=st.text_area('Edit definitions (one per line)',height=200,key=key,
                      on_change=_remember_definition_draft,args=(key,))
    return [line.strip() for line in text.splitlines() if line.strip()]


def definition_heatmap(matrix,labels,title):
    # Short axes leave room for the matrix; complete labels remain in hover and key.
    ticks=[f'D{i+1}' for i in range(len(labels))]
    wrapped=['<br>'.join(html.escape(line) for line in textwrap.wrap(label,65)) for label in labels]
    custom=[[[wrapped[i],wrapped[j]] for j in range(len(labels))] for i in range(len(labels))]
    fig=go.Figure(go.Heatmap(z=matrix,x=ticks,y=ticks,customdata=custom,colorscale='RdBu',
                            zauto=True,hovertemplate='%{customdata[0]}<br>↔ %{customdata[1]}<br>%{z:.4f}<extra></extra>'))
    side=max(440,len(labels)*42+160)
    fig.update_layout(title=title,height=side,margin=dict(l=65,r=85,t=70,b=65),
                      xaxis=dict(tickmode='array',tickvals=ticks,tickangle=-45,tickfont=dict(size=12),constrain='domain'),
                      yaxis=dict(tickmode='array',tickvals=ticks,tickfont=dict(size=12),autorange='reversed',scaleanchor='x',scaleratio=1))
    return fig


def render_definitions():
    st.header('Definitions')
    st.caption(('Choose the senses you expect the word to have from the definitions below. ' if DEMO else
                'Write the senses you expect the word to have as short definitions, one per line, or fetch them from a dictionary and edit them. ')
               +'The language model reads each definition, and every usage is then described by how far it is from each one. '
               'The definitions are your hypotheses: change them and create the space again as often as you like.')
    eu=st.session_state.embedded_usages
    if eu is None:
        st.info('Open a word in Choose a word first.' if DEMO else 'Load data and embed usages first.')
        return
    data=st.session_state.target_word_data
    render_grouping_controls(data,'definitions')
    several=words_active(data)
    if several:
        st.caption('With different words, one set of definitions serves as shared axes for all of them. By default each definition is read '
                   'on its own, as a whole sentence (Definition only, Whole input under Advanced definition settings), so it is not tied to one word.')
    if DEMO:
        from semlens.app.demo import render_prepared_definitions
        raw=render_prepared_definitions()
    else:
        raw=_definition_inputs(data,eu,several)
    space=st.session_state.def_space_all
    if space is None:
        return
    if raw!=st.session_state.definitions_raw:
        st.caption('The plots use the last definitions map. Click **Create the definitions map** to apply your edits.')
    labels=[s.split(': ',1)[-1] if ': ' in s else s for s in st.session_state.definitions_formatted]
    st.divider()
    st.caption('The plots show cosine similarity to each definition. Larger values mean closer to that definition.')
    view=current_view(data)
    shown=view.embeddings(space)
    render_plot(view.data,shown,key='defs',definition_labels=labels,hover_notes=view.hover_notes(),
                download_columns=view.download_columns(),noun=view.noun)
    render_definition_distribution(view.data,shown,labels)
    from semlens.app.annotation_store import get_annotations
    render_comparison(view.data,shown,key='defs',definition_labels=labels,noun=view.noun,annotations=view.annotations(get_annotations()))
    with st.expander('Definition similarity and correlation',key='definition_heatmaps',on_change='rerun') as panel:
        if panel.open:
            vectors=st.session_state.definition_embeddings.numpy()
            normalised=vectors/np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-12)
            similarity=np.clip(normalised@normalised.T,-1,1)
            if st.session_state.distance_metric=='euclidean':
                similarity=1/(1+np.linalg.norm(vectors[:,None]-vectors[None,:],axis=2))
            matrices=[('Definition similarity',similarity)]
            if len(labels)>1 and len(space)>1:
                with np.errstate(invalid='ignore',divide='ignore'):
                    correlation=np.corrcoef(space.numpy(),rowvar=False)
                matrices.append(('Correlation of definition similarities',correlation))
            for title,matrix in matrices:
                fig=definition_heatmap(matrix,labels,title)
                plot_chart(fig,width='stretch')
            readable_table(pd.DataFrame({'Axis label':[f'D{i+1}' for i in range(len(labels))],'Definition':labels}),text_columns=['Definition'])
            st.caption('D1, D2, … follow the definition input order. Hover a cell to read both complete definitions; use fullscreen for a larger matrix.')
            st.caption('Each colour scale adapts to the values in its matrix. Compare the numeric values and colour bars when reading different heatmaps.')
            st.caption('Empty correlation cells indicate a constant feature with undefined correlation.')



def _definition_inputs(data,eu,several):
    """The definition source, its editor, the advanced settings and the button that creates the map; returns the definitions in the editor."""
    sources=['Manual input','Wiktionary','JSON file']
    remembered=st.session_state.get('_definition_source')
    source=st.selectbox('Definition source',sources,index=sources.index(remembered) if remembered in sources else 0)
    st.session_state['_definition_source']=source
    raw=[]
    if source=='Manual input':
        # Typed definitions are kept as a draft, like fetched ones, so leaving
        # the workspace before creating the space does not discard them.
        key=f'def_text_{data.word}_{st.session_state.data_revision}'
        drafts=st.session_state.setdefault('_definition_drafts',{})
        drafts.setdefault(key,'\n'.join(st.session_state.definitions_raw))
        if key not in st.session_state:
            st.session_state[key]=drafts[key]
        raw=[s.strip() for s in st.text_area('One definition per line',height=160,key=key,
                                             on_change=_remember_definition_draft,args=(key,)).splitlines() if s.strip()]
    elif source=='Wiktionary':
        with st.expander('Dictionary settings'):
            edition=st.text_input('Wiktionary edition',value='en',
                                  help='The language code of the Wiktionary to read: en, de, fr, es, sv, … Definitions are written in that edition’s language.')
            language=st.text_input('Language section heading',value='English',
                                   help='The heading of the language section to read, as that edition writes it: English or German on en.wiktionary.org, '
                                        'Deutsch on de.wiktionary.org. If no section has this heading, the edition’s own language is read. '
                                        'For definitions of a non-English word written in English, keep the en edition and enter the language here.')
        origin=('wiktionary',data.word,edition,language)
        origin_key=_definition_editor_key(origin)
        entries_by_origin=st.session_state.setdefault('_wiktionary_entries',{})
        replace=False
        if st.button('Fetch definitions'):
            try:
                entries_by_origin[origin_key]=[tuple(entry) for entry in fetch_wiktionary_entries(data.word,language=edition,target_language_name=language)]
                st.session_state.pop(f'wiktionary_pos_{origin_key}',None)
                replace=True
                if not entries_by_origin[origin_key]:
                    st.warning('No definitions found for that language section. Check the edition and section heading under Dictionary settings, or enter definitions below.')
            except Exception as exc:
                st.error(str(exc))
        entries=entries_by_origin.get(origin_key)
        fetched=None
        if entries is not None:
            kinds=list(dict.fromkeys(kind for kind,_ in entries))
            chosen=kinds
            if len(kinds)>1:
                chosen=st.multiselect('Parts of speech to include',kinds,default=kinds,key=f'wiktionary_pos_{origin_key}',
                                      on_change=_flag_pos_change,args=(origin_key,),
                                      help='The dictionary lists every part of speech together. Removing one here rebuilds the list below, replacing any edits.')
                replace=replace or st.session_state.pop(f'_pos_changed_{origin_key}',False)
            fetched=[definition for kind,definition in entries if kind in chosen]
            counts=', '.join(f'{sum(k==kind for k,_ in entries)} {kind.lower()}' for kind in kinds)
            if entries:
                st.caption(f'Fetched {len(entries)} definitions ({counts}). Usage labels such as (figurative) or (economics) are kept in brackets; delete any you do not want embedded.')
        legacy=st.session_state.pop('_fetched_definitions',None)
        if fetched is None and legacy and legacy[0]==data.word:
            fetched=legacy[1]
        raw=_edit_definitions(origin,fetched,replace=replace)
        st.caption('Edit, add or remove definitions, then click **Create the definitions map** to apply them. Fetching again replaces this draft.')
    else:
        upload=st.file_uploader('Definitions JSON',type=['json'])
        if upload:
            try:
                content=json.loads(upload.getvalue())
                raw=content.get(data.word,content.get(data.word.split('_')[0],[]))
                if not isinstance(raw,list) or not all(isinstance(s,str) for s in raw):
                    raise ValueError('Expected a JSON object mapping words to lists of definitions.')
                if not raw:
                    st.info(f'No definitions found for {data.word}.')
                origin=('json',data.word,hashlib.sha256(upload.getvalue()).hexdigest())
                raw=_edit_definitions(origin,raw)
                st.caption('Edit, add or remove definitions, then click **Create the definitions map** to apply them.')
            except Exception as exc:
                st.error(str(exc))
                raw=[]
    settings=st.session_state.definition_settings
    with st.expander('Advanced definition settings'):
        presets={'Word: definition':'{word}: {definition}','Definition: word':'{definition}: {word}',
                 'Definition only':'{definition}','Custom':'custom'}
        # Different words: a definition is not tied to the target word, so by default it is read alone.
        current=settings.get('template','{definition}' if several else '{word}: {definition}')
        default=next((name for name,template in presets.items() if template==current),'Custom')
        preset=st.selectbox('Input format',list(presets),index=list(presets).index(default))
        template=st.text_input('Template',value=current,help='Use {word} and {definition}.') if preset=='Custom' else presets[preset]
        target=data.word
        if '{word}' in template:
            target=st.text_input('Target word in the definitions',value=settings.get('target_word') or data.word,
                                 help='What is written at {word}, for example another form of the word. Empty: the analysed word.').strip() or data.word
        readouts=['Target word','Whole input']
        default_readout=settings.get('readout',eu.metadata.get('representation','word'))
        readout_label=st.selectbox('Representation to extract',readouts,index=1 if default_readout=='sentence' or preset=='Definition only' else 0,
                                  key=f'def_readout_{st.session_state.data_revision}_{eu.metadata.get("representation","word")}_{preset}',
                                  help='Defaults to the representation used for the usages. You can override it here.')
        readout='word' if readout_label=='Target word' else 'sentence'
        st.caption('Definitions use the same encoder and layer as the usages. Whole input averages the text-token vectors. '
                   'Target word averages the tokens of the word the template adds. To use words inside a definition instead, put '
                   '`<t>` and `</t>` around them in the list above: `a <t>bubble</t> of gas in a liquid`.')
        model_id=eu.metadata.get('model_id','')
        if not model_id:
            model_id=st.text_input('Original embedding model ID',help='Use the encoder that produced the uploaded usage vectors.')
        layer=int(eu.metadata.get('layer',-1))
        # Definitions are marked exactly when the usages were, so both sit in the same space.
        markers=bool(eu.metadata.get('target_markers')) and readout=='word'
        st.caption(f'Model: {model_id or "not specified"} · Layer: {layer}')
        if raw:
            try:
                inputs,spans=definition_inputs(data.word,format_definitions(data.word,raw),template=template,readout=readout,target=target)
                # The first input shows the template; those with their own marked words are all worth checking.
                own=[i for i,text in enumerate(format_definitions(data.word,raw)) if text!=strip_target_marks(text)]
                previewed=own or [0]
                st.code('\n'.join(mark_target(inputs[i],spans[i])[0] if markers else inputs[i] for i in previewed),language=None)
                if readout=='word':
                    pooled=list(dict.fromkeys(inputs[i][slice(*spans[i])] for i in previewed))
                    st.caption('Tokens averaged: '+', '.join(f'“{text}”' for text in pooled)+'.')
                if markers:
                    st.caption('The usages were embedded with XL-LEXEME target markers, so the target of each definition is marked in the same way. '
                               'A word inside the definition text is marked only if you mark it yourself.')
            except ValueError as exc:
                st.info(str(exc))
    current=st.session_state.definitions_raw
    if st.session_state.def_space_all is not None and raw and raw!=current:
        st.caption(f'Creating the map replaces the {len(current)} definition{"s" if len(current)!=1 else ""} in use now. '
                   'Annotations and senses are not affected.')
    if model_id and not model_is_downloaded(model_id):
        st.caption(f'Creating the map reads the definitions with {model_id}, which is downloaded first (once).')
    if st.button('Create the definitions map',type='primary',
                 help='The definitions map (definition space) places every usage by its similarity to each definition: which of your senses is it nearest?'):
        try:
            if not raw:
                raise ValueError('Add at least one definition.')
            if not model_id:
                raise ValueError('Specify the original encoder in Advanced definition settings.')
            formatted=format_definitions(data.word,raw)
            # Validate the template before loading a model.
            definition_inputs(data.word,formatted,template=template,readout=readout,target=target)
            with st.spinner('Embedding definitions…'):
                model=get_model(model_id,eu.metadata.get('revision'))
                vectors=embed_definitions(model,data.word,formatted,layer=layer,template=template,readout=readout,
                                         max_length=int(eu.metadata.get('max_length',256)),target_markers=markers,target=target)
                if vectors.shape[1]!=eu.dim:
                    raise ValueError('The selected model does not match the uploaded embedding dimensions.')
                projected=project_to_definition_space(eu.embeddings,vectors)
            reset_downstream_of('definitions')
            st.session_state.definitions_raw=raw
            # Labels and downloads show the definitions without the marks.
            st.session_state.definitions_formatted=[strip_target_marks(text) for text in formatted]
            st.session_state.definition_embeddings=vectors
            st.session_state.def_space_all=projected
            st.session_state.definition_settings={'template':template,'readout':readout,'model_id':model.name,'layer':layer,'target_markers':markers,'target_word':target}
            if any(text!=strip_target_marks(text) for text in raw):
                # A saved analysis keeps only the plain definitions; this brings the marks back into the editor.
                st.session_state.definition_settings['marked_definitions']=raw
            st.success(f'Created {len(formatted)} definition dimensions.')
        except Exception as exc:
            st.error(str(exc))
    return raw
