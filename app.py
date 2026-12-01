"""IEFNN Interpretability Playground: run with `streamlit run app.py`."""
from collections import Counter
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
import streamlit as st
from demo import simulate, export, DRIFTS
from interpretability import readable_snapshot
import plots
import matplotlib.pyplot as plt

st.set_page_config(page_title='IEFNN | Interpretability Playground',layout='wide',page_icon='📈')
st.title('IEFNN | Interpretability Playground')
st.markdown('**Interpretable Evolving Fuzzy Neural Network** · [IEEE Access paper](https://doi.org/10.1109/ACCESS.2026.3757206)')
st.caption('Educational reconstruction • synthetic binary classification • not original benchmark code')

with st.sidebar:
    st.header('Stream & model settings')
    with st.form('settings'):
        drift=st.selectbox('Concept drift',DRIFTS,index=2)
        n=st.slider('Total observations',300,3000,1800,step=100)
        seed=st.number_input('Random seed',min_value=0,max_value=2147483647,value=42,step=1)
        budget=st.slider('Maximum rules',2,20,8)
        epsilon=st.slider('Coverage threshold ε',.05,.5,.1,step=.05)
        tau=st.slider('Bhattacharyya threshold τD',.1,2.,.5,step=.1)
        sigma=st.slider('Birth standard deviation σ₀ (scaled units)',.25,1.5,.75,step=.05)
        run=st.form_submit_button('Run experiment',type='primary')
    st.caption('Settings apply when Run experiment is pressed. The model never sees the known drift times. Checkpoints are recorded every 10 observations.')

if run or 'iefnn_data' not in st.session_state:
    with st.spinner('Running test-then-train and capturing rule states…'):
        try:
            result=simulate(int(n),int(seed),drift,budget,epsilon,tau,sigma)
        except (ValueError, FloatingPointError) as exc:
            st.error(str(exc)); st.stop()
        st.session_state['iefnn_data']=result
        st.session_state['run_id']=st.session_state.get('run_id',0)+1

data=st.session_state['iefnn_data']; s=data['summary']; d=s['final_diagnostics']; run_id=st.session_state.get('run_id',0)
st.caption(f"Active run: {s['drift']} | seed {s['seed']} | {s['n']} samples ({s['bootstrap']} bootstrap) | ε={s['epsilon']:g} | τD={s['tau_d']:g} | budget={s['max_rules']} | σ₀={s['sigma0']:g}")
a,b,c,e,f=st.columns(5)
a.metric('Prequential accuracy',f"{s['accuracy']:.1%}")
b.metric('Last 100 predictions',f"{d['rolling_accuracy']:.1%}")
c.metric('Final rules',f"{s['final_rules']}/{s['max_rules']}")
e.metric('Final window coverage',f"{d['coverage']:.1%}")
f.metric('Final violating pairs',f"{d['overlap']:.1%}")
st.caption('Coverage and separation are monitored targets; only the rule budget is enforced as a hard bound after adaptation. Scores are not probabilities.')


def chart(fig):
    st.pyplot(fig,clear_figure=False); plt.close(fig)


def export_zip(data):
    # Download numerical diagnostics without rerunning the learner.
    buffer=BytesIO()
    with TemporaryDirectory() as tmp:
        export(data,Path(tmp),figures=False)
        with ZipFile(buffer,'w',ZIP_DEFLATED) as z:
            for path in sorted(Path(tmp).iterdir()): z.write(path,path.name)
    return buffer.getvalue()


checkpoints=data['checkpoints']; cards=data['local_cards']; times=[r['t'] for r in checkpoints]
phase_labels={v['t']:p for p,v in data['snapshots'].items()}
selected=st.select_slider('Inspect checkpoint (zero-based sample index)',options=times,value=times[-1],key=f'checkpoint_{run_id}',
                          format_func=lambda t:f"{t} ({phase_labels[t]})" if t in phase_labels else str(t))
i=times.index(selected); snap=checkpoints[i]; card=cards[i]
st.info('At a selected t: local explanation = BEFORE learning from that observation; rule state and matrices = AFTER learning. The two states may have different rule IDs.')

performance,rules,members,features,structure,local=st.tabs(['Predictive performance','Rule evolution','Fuzzy memberships','Feature relevance','Structural interpretability','Local explanations'])
with performance:
    chart(plots.accuracy(data)); chart(plots.confusion(data))
    st.write(f"Overlap-conditioned errors: {s['overlap_conditioned_errors']} of {s['evaluated']-sum(s['confusion'][k][k] for k in range(2))} misclassifications.")
    st.caption('Eq. 43 weights only errors whose two most responsible rules violate the separation threshold. This is an association diagnostic, not a causal explanation.')
with rules:
    chart(plots.evolution(data)); chart(plots.trajectories(data))
    counts=Counter(r['rule_id'] for r in data['trajectory']); ids=[rid for rid,_ in counts.most_common()]
    common=set.intersection(*[set(v['rule_ids']) for v in data['snapshots'].values()])
    st.write('Persistent IDs in all three phase snapshots: '+(', '.join(f'R{i}' for i in sorted(common)) or 'None'))
    rid=st.selectbox('Track a rule ID',ids,key=f'rule_id_{run_id}',format_func=lambda r:f'R{r} — {counts[r]} checkpoints')
    feature=st.selectbox('Feature in premise trajectory',s['feature_names'],index=1)
    chart(plots.rule_detail(data,rid,feature))
    st.caption('Shaded spread is ± one Gaussian standard deviation, not a confidence interval. Black x markers in margin trajectories indicate class flips with small premise changes (DB < 0.05) between stored checkpoints.')
    rows=[]
    for phase,p in data['snapshots'].items():
        r=next((r for r in p['premises'] if r['id']==rid),None)
        rows.append(dict(phase=phase,t=p['t'],status='Present' if r else 'Absent',dominant_class=r['dominant_class'] if r else None,
                         center=r['center'][p['feature_names'].index(feature)] if r else None,
                         sigma=r['sigma'][p['feature_names'].index(feature)] if r else None,
                         signed_margin=r['margin'] if r else None))
    st.dataframe(rows,hide_index=True)
    st.subheader(f'Readable IF–THEN rules at t={selected} (post-update)')
    cutoff=st.slider('Display relevance cutoff (does not change model)',0.,1.,.05,step=.05)
    st.code('\n\n'.join(readable_snapshot(snap,cutoff)),language='text')
    st.subheader('Logged structural events')
    st.write(s['online_events']); st.dataframe([r for r in data['events'] if r['t']>=s['bootstrap']],hide_index=True)
with members:
    name=st.selectbox('Membership feature',s['feature_names'],index=1)
    compare=st.radio('View',('Three phase comparison','Selected checkpoint'),horizontal=True)
    chart(plots.memberships(data['snapshots'] if compare=='Three phase comparison' else {'selected':snap},name))
    st.caption('Gaussian curves are displayed in original feature units; all dimensions stay in the model. Colors are consistent across the phases shown.')
with features:
    chart(plots.feature_impacts(data))
    st.dataframe([dict(phase=p,t=v['t'],**dict(zip(s['feature_names'],v['feature_weights']))) for p,v in data['snapshots'].items()],hide_index=True)
    st.caption('Global BDB-K impacts represent relative class separability, not causal contributions or probabilities.')
with structure:
    chart(plots.indices(data)); chart(plots.matrices(snap)); chart(plots.raw_distance(snap,s['tau_d']))
    diag=data['history'][i]
    st.write({k:diag[k] for k in ('coverage','overlap','min_distance','budget_occupancy')})
    st.caption('Similarity and display distinguishability use exp(-DB) and 1-exp(-DB). Consequent consistency is an explicitly chosen demo metric 1/(1+||vi-vj||₂). The raw DB is used for threshold decisions. Budget occupancy is not an increasing simplicity score.')
with local:
    st.subheader(f'Pre-update explanation at t={selected}')
    st.write(f"True class: **{card['true']}** | Predicted class: **{card['prediction']}** | Maximum Gaussian coverage: **{card['gaussian_coverage']:.4f}**")
    st.write('Input (original units)',card['input'])
    st.dataframe([dict(class_id=k,score=card['scores'][k],conditional_variance=card['conditional_score_variance'][k],
                       diagonal_approximation=card['conditional_score_variance_diagonal'][k]) for k in range(2)],hide_index=True)
    top=st.slider('Top rules to display',1,max(2,len(card['rules'])),min(5,len(card['rules'])),key=f'top_{run_id}_{selected}') if len(card['rules'])>1 else 1
    chart(plots.local_explanation(card,top))
    st.dataframe([dict(rule=f"R{r['id']}",responsibility=r['responsibility'],activation=r['activation'],
                       consequent_0=r['consequent'][0],consequent_1=r['consequent'][1],
                       contribution_0=r['contribution'][0],contribution_1=r['contribution'][1]) for r in card['rules']],hide_index=True)
    st.caption('All rules are included in the table and total scores, even when the chart displays fewer. The BRLS variance rᵀPr is conditional on the current responsibilities; it is not calibrated classification confidence.')

st.divider()
st.download_button('Download current run (JSON / CSV / rules)',export_zip(data),file_name='iefnn_diagnostics.zip',mime='application/zip')
st.caption('This app stores diagnostic checkpoints for inspection. The online learner itself uses recursive sufficient statistics; diagnostic history is not constant-memory.')
