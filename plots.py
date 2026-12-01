"""Plot actual simulation diagnostics, with explicit pre/post-update timing."""
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from interpretability import membership_curve


def style():
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'figure.dpi':130,'axes.titleweight':'semibold','font.family':'DejaVu Sans'})


def transition(ax,s):
    a,b=s['region']; d=s['drift']
    if d=='gradual': ax.axvspan(a,b,color='gray',alpha=.13,label='Known transition')
    elif d=='abrupt': ax.axvline(a,color='gray',ls='--',label='Known transition')
    elif d=='recurring': ax.axvspan(a,b,color='gray',alpha=.13,label='Regime B')


def base(data,title,ylabel):
    style(); fig,ax=plt.subplots(figsize=(9,3.8)); ax.set(title=title,xlabel='Stream observation (0-based)',ylabel=ylabel)
    transition(ax,data['summary']); ax.grid(alpha=.18); return fig,ax


def accuracy(data):
    fig,ax=base(data,'Prequential predictive performance','Accuracy'); h=data['history']; t=[r['t'] for r in h]
    for key,label in [('rolling_accuracy','Rolling (100)'),('cumulative_accuracy','Cumulative')]: ax.plot(t,[r[key] for r in h],label=label)
    ax.set_ylim(0,1.04); ax.legend(loc='lower right'); return fig


def indices(data):
    fig,ax=base(data,'Structural interpretability diagnostics','Index / fraction'); h=data['history']; t=[r['t'] for r in h]
    for key,label in [('coverage','Window coverage'),('overlap','Violating-pair fraction'),('budget_occupancy','Budget occupancy')]: ax.plot(t,[r[key] for r in h],label=label)
    ax.set_ylim(-.04,1.06); ax.legend(loc='best'); return fig


def evolution(data):
    fig,ax=base(data,'Rule count and logged structural operations','Rules'); h=data['history']; t=[r['t'] for r in h]; b=data['summary']['max_rules']
    ax.step(t,[r['rules'] for r in h],where='post',label='Current rules'); ax.axhline(b,ls=':',label='Rule budget')
    for i,(kind,mark) in enumerate(zip(['birth','merge','prune','dilate','shrink'],['^','v','x','o','s'])):
        ts=[e['t'] for e in data['events'] if e['event']==kind and e['t']>=t[0]]
        if ts: ax.scatter(ts,np.full(len(ts),b+1+i*.7),s=12,marker=mark,label=kind,alpha=.7)
    ax.set_ylim(0,b+4.8); ax.legend(ncol=3,fontsize=8,loc='lower right'); return fig


def feature_impacts(data):
    style(); fig,ax=plt.subplots(figsize=(9,3.3)); h=data['history']; t=[r['t'] for r in h]; names=data['summary']['feature_names']
    W=np.array([[r[f'weight_{k}'] for r in h] for k in names]); im=ax.pcolormesh(t,np.arange(len(names)),W,shading='nearest',vmin=0,vmax=1)
    ax.set(yticks=np.arange(len(names)),yticklabels=names,xlabel='Stream observation (0-based)',title='Online BDB-K feature impacts (relative, not probabilities)')
    s=data['summary']; a,b=s['region']
    if s['drift']!='static':
        ax.axvline(a,color='white',ls='--',lw=1); ax.axvline(b,color='white',ls='--',lw=1)
    fig.colorbar(im,ax=ax,label='Relative impact'); return fig


def trajectories(data,rule_ids=None):
    fig,ax=base(data,'Persistent rule trajectories','Signed margin (class 1 - class 0)'); tr=data['trajectory']
    if rule_ids is None: rule_ids=[rid for rid,_ in Counter(r['rule_id'] for r in tr).most_common(6)]
    for rid in rule_ids:
        rows=[r for r in tr if r['rule_id']==rid]; ax.plot([r['t'] for r in rows],[r['margin'] for r in rows],label=f'R{rid}')
        flags=[r for r in rows if r['small_premise_class_flip']==1]
        if flags: ax.scatter([r['t'] for r in flags],[r['margin'] for r in flags],marker='x',s=30,color='black')
    ax.axhline(0,color='gray',lw=.8); ax.legend(fontsize=8,ncol=3); return fig


def rule_detail(data,rid,feature):
    style(); rows=[r for r in data['trajectory'] if r['rule_id']==rid]; t=[r['t'] for r in rows]
    fig,axes=plt.subplots(3,1,figsize=(9,7),sharex=True)
    c=np.array([r[f'center_{feature}'] for r in rows]); sd=np.array([r[f'sigma_{feature}'] for r in rows]);
    axes[0].plot(t,c,label='Center'); axes[0].fill_between(t,c-sd,c+sd,alpha=.18,label='Center +/- sigma (spread)'); axes[0].set_ylabel(feature)
    axes[1].plot(t,[r[f'weight_{feature}'] for r in rows],label='Global feature impact'); axes[1].set_ylim(-.04,1.04); axes[1].set_ylabel('Impact')
    axes[2].plot(t,[r['consequent_0'] for r in rows],label='Class 0 coefficient'); axes[2].plot(t,[r['consequent_1'] for r in rows],label='Class 1 coefficient'); axes[2].set_ylabel('Coefficient'); axes[2].set_xlabel('Stream observation (0-based)')
    for ax in axes: transition(ax,data['summary']); ax.grid(alpha=.16); ax.legend(loc='best',fontsize=8)
    fig.suptitle(f'Rule R{rid}: premise, feature impact and consequents'); return fig


def memberships(snapshots,feature):
    """Use actual Gaussian parameters in original feature units; colors encode persistent IDs."""
    style(); items=list(snapshots.items()); j=items[0][1]['feature_names'].index(feature)
    fig,axes=plt.subplots(len(items),1,figsize=(9,2.7*len(items)),sharex=True,squeeze=False)
    all_rules=[r for _,s in items for r in s['premises']]
    lo=min(r['center'][j]-3*r['sigma'][j] for r in all_rules); hi=max(r['center'][j]+3*r['sigma'][j] for r in all_rules)
    x=np.linspace(lo,hi,600); ids=sorted({r['id'] for r in all_rules}); cmap=plt.get_cmap('tab20'); colors={rid:cmap(i%20) for i,rid in enumerate(ids)}
    for ax,(phase,s) in zip(axes[:,0],items):
        for r in s['premises']:
            ax.plot(x,membership_curve(r['center'][j],r['sigma'][j],x),color=colors[r['id']],label=f"R{r['id']}")
        ax.set(title=f"{phase.capitalize()} | t={s['t']} (post-update) | impact={s['feature_weights'][j]:.3f}",ylabel='Membership',ylim=(-.02,1.05)); ax.grid(alpha=.16)
        ax.legend(ncol=min(8,len(s['premises'])),fontsize=7,loc='upper center',bbox_to_anchor=(.5,1.0),framealpha=.8)
    axes[-1,0].set_xlabel(f'{feature} (original units)'); fig.suptitle('Gaussian membership functions across time'); return fig


def matrices(s):
    style(); fig,axes=plt.subplots(1,3,figsize=(12,3.9)); ids=[f'R{i}' for i in s['rule_ids']]
    for ax,key,title in zip(axes,['similarity','display_distinguishability','consequent_consistency'],['Similarity: exp(-DB)','Distinguishability: 1 - exp(-DB)','Consequent consistency*']):
        im=ax.imshow(s[key],vmin=0,vmax=1,cmap='viridis'); ax.set(title=title,xticks=range(len(ids)),yticks=range(len(ids)),xticklabels=ids,yticklabels=ids); ax.tick_params(axis='x',rotation=90,labelsize=7); ax.tick_params(axis='y',labelsize=7)
    fig.subplots_adjust(left=.06,right=.89,top=.8,bottom=.22,wspace=.35); cax=fig.add_axes([.92,.23,.015,.52]); fig.colorbar(im,cax=cax)
    fig.suptitle(f"Rule matrices | t={s['t']} (post-update)"); fig.text(.5,.025,'* Demo coefficient similarity: 1 / (1 + Euclidean distance); raw DB is used for threshold checks.',ha='center',fontsize=8)
    return fig


def raw_distance(s,tau):
    style(); fig,ax=plt.subplots(figsize=(5.6,4.8)); ids=[f'R{i}' for i in s['rule_ids']]; im=ax.imshow(s['raw_distance'],cmap='viridis')
    ax.set(xticks=range(len(ids)),yticks=range(len(ids)),xticklabels=ids,yticklabels=ids,title=f"Raw Bhattacharyya distance | t={s['t']}\nThreshold = {tau:g} (off-diagonal pairs)"); ax.tick_params(axis='x',rotation=90,labelsize=8); ax.tick_params(axis='y',labelsize=8); fig.colorbar(im,ax=ax,label='Distance'); return fig


def local_explanation(c,top_k=5):
    style(); top=c['rules'][:top_k]; x=np.arange(len(top)); vals=np.array([r['contribution'] for r in top]); fig,ax=plt.subplots(figsize=(8,4))
    ax.bar(x-.18,vals[:,0],width=.36,label='Class 0'); ax.bar(x+.18,vals[:,1],width=.36,label='Class 1'); mass=sum(r['responsibility'] for r in top)
    ax.set(xticks=x,xticklabels=[f"R{r['id']}\nr={r['responsibility']:.2f}" for r in top],ylabel='Additive score contribution',title=f"Pre-update explanation | t={c['t']} | true={c['true']}, predicted={c['prediction']}\nShown responsibility mass: {mass:.1%}")
    ax.axhline(0,color='gray',lw=.8); ax.legend(); return fig


def confusion(data):
    style(); s=data['summary']; fig,axes=plt.subplots(1,2,figsize=(8,3.7))
    for ax,vals,title,fmt in [(axes[0],s['confusion'],'All predictions','d'),(axes[1],s['overlap_conditioned_confusion'],'Overlap-conditioned errors','.4f')]:
        v=np.asarray(vals); vmax=max(float(v.max()),1e-12); im=ax.imshow(v,vmin=0,vmax=vmax,cmap='Blues'); ax.set(title=title,xlabel='Predicted class',ylabel='True class',xticks=[0,1],yticks=[0,1]);
        for i in range(2):
            for j in range(2): ax.text(j,i,format(v[i,j],fmt),ha='center',va='center',color='white' if v[i,j]>vmax*.55 else 'black')
    fig.suptitle('Standard counts vs. weighted structural error (Eq. 43)'); return fig


def save_all(data,out):
    out=Path(out)
    def save(fig,name,tight=True):
        if tight: fig.tight_layout()
        fig.savefig(out/name,dpi=160,bbox_inches='tight'); plt.close(fig)
    for fun,name in [(accuracy,'accuracy'),(indices,'structural_indices'),(evolution,'rule_evolution'),(feature_impacts,'feature_impacts'),(trajectories,'rule_trajectories'),(confusion,'confusion')]: save(fun(data),f'{name}.png')
    for name in data['summary']['feature_names']: save(memberships(data['snapshots'],name),f'memberships_{name}.png')
    for phase,s in data['snapshots'].items():
        save(matrices(s),f'matrices_{phase}.png',tight=False); save(raw_distance(s,data['summary']['tau_d']),f'distance_{phase}.png')
    for phase,c in data['cards'].items(): save(local_explanation(c),f'local_{phase}.png')
    save(local_explanation(data['cards']['after']),'local_explanation.png')
    # Prefer a persistent rule that changes dominant class across the
    # three named phases; otherwise select the longest sampled lifetime.
    phases=list(data['snapshots'].values())
    common=set.intersection(*(set(s['rule_ids']) for s in phases))
    changed=[rid for rid in sorted(common) if len({r['dominant_class'] for s in phases for r in s['premises'] if r['id']==rid})>1]
    rid=changed[0] if changed else Counter(r['rule_id'] for r in data['trajectory']).most_common(1)[0][0]
    save(rule_detail(data,rid,'sensor_B'),'persistent_rule.png')
