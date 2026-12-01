"""Run an illustrative IEFNN stream and export interpretability diagnostics."""
import argparse
from collections import Counter, deque
import csv
import json
from pathlib import Path
import numpy as np
from iefnn import IEFNN
from interpretability import snapshot, trajectory_rows

NAMES = ['sensor_A','sensor_B','noise']
DRIFTS = ['static','abrupt','gradual','recurring']


def make_stream(n=1800,seed=42,drift='gradual'):
    """New synthetic toy generator, NOT Agrawal or an original benchmark.

    Sensor B replaces A as the relevant feature. One region moves.
    Recurring drift switches A -> B -> A. Drift times are never fed to IEFNN.
    """
    rng=np.random.default_rng(seed)
    t=np.arange(n); center=n//2; width=max(1,n//5)
    if drift=='static': prob=np.zeros(n); region=(center,center)
    elif drift=='abrupt': prob=(t>=center).astype(float); region=(center,center)
    elif drift=='gradual': prob=np.clip((t-(center-width/2))/width,0,1); region=(center-width/2,center+width/2)
    elif drift=='recurring':
        region=(n//3,2*n//3); prob=((t>=region[0])&(t<region[1])).astype(float)
    else: raise ValueError(f'Unknown drift: {drift}')
    regime=rng.random(n)<prob
    signs=rng.choice([-1.,1.],size=(n,2))
    X=signs*1.6+rng.normal(0,.35,(n,2))
    X[regime & (signs[:,1]>0),1]+=1.8
    X=np.column_stack([X,rng.normal(0,.45,n)])
    y=np.where(regime,X[:,1]>0,X[:,0]>0).astype(int)
    y=np.where(rng.random(n)<.03,1-y,y)
    return X,y,region


def phase_times(n,init,region,drift):
    a,b=region
    if drift=='static': times=(init+(n-init)//4,init+(n-init)//2,n-1)
    elif drift=='abrupt': times=(int(a)-max(1,n//18),int(a),n-1)
    else: times=(int(a)-1,int((a+b)/2),min(n-1,int(b)+max(1,n//18)))
    return {t:p for t,p in zip(times,('before','during','after'))}


def write_csv(path,rows,fields=None):
    fields=list(rows[0]) if rows else fields
    if not fields: return
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def simulate(n=1800,seed=42,drift='gradual',budget=8,epsilon=.1,tau=.5,sigma0=.75,checkpoint_every=10):
    """Train once, return independent diagnostic history, no filesystem writes.

    Cards are PRE-update; snapshots and trajectory rows are POST-update.
    All predictions use test-then-train. Diagnostics are sampled checkpoints.
    """
    if n<200 or checkpoint_every<1: raise ValueError('Use at least 200 observations and a positive checkpoint interval')
    X,y,region=make_stream(n,seed,drift); init=max(40,n//6)
    mu=X[:init].mean(0); scale=X[:init].std(0); scale=np.where(scale<1e-9,1,scale)
    Xs=(X-mu)/scale
    model=IEFNN(max_rules=budget,epsilon=epsilon,tau_d=tau,sigma0=sigma0).fit(Xs[:init],y[:init])
    history=[]; snapshots={}; cards={}; trajectory=[]; checkpoints=[]; local_cards=[]
    confusion=np.zeros((2,2),dtype=int); structural_conf=np.zeros((2,2)); overlap_errors=0
    window=deque(Xs[:init],maxlen=200); correct=deque(maxlen=100); total=0
    phases=phase_times(n,init,region,drift)
    for t in range(init,n):
        x,label=Xs[t],int(y[t])
        capture=t==init or t%checkpoint_every==0 or t in phases or t==n-1
        pred=model.predict_one(x); ok=int(pred==label); total+=ok; correct.append(ok)
        confusion[label,pred]+=1
        if not ok or capture:
            card=model.explain_one(x)
            if not ok and card['top_two_distance'] is not None and card['top_two_distance']<model.tau_d:
                structural_conf[label,pred]+=card['rules'][0]['responsibility']*card['rules'][1]['responsibility']
                overlap_errors+=1
            if capture:
                card=dict(t=t,true=label,input=dict(zip(NAMES,X[t].tolist())),**card)
                local_cards.append(card)
                if t in phases: cards[phases[t]]=card
        model.learn_one(x,label); window.append(x)
        if capture:
            diag=model.diagnostics(np.array(window))
            history.append(dict(t=t,rolling_accuracy=float(np.mean(correct)),cumulative_accuracy=total/(t-init+1),**diag,
                                **{f'weight_{k}':float(v) for k,v in zip(NAMES,model.weights)}))
            s=snapshot(model,NAMES,mu,scale)
            trajectory.extend(trajectory_rows(s,checkpoints[-1] if checkpoints else None))
            checkpoints.append(s)
            if t in phases: snapshots[phases[t]]=s
    summary=dict(seed=seed,drift=drift,n=n,bootstrap=init,evaluated=n-init,accuracy=total/(n-init),final_rules=len(model.rules),
                 final_diagnostics=history[-1],events=dict(Counter(e['event'] for e in model.events)),
                 online_events=dict(Counter(e['event'] for e in model.events if e['t']>=init)),
                 confusion=confusion.tolist(),overlap_conditioned_confusion=structural_conf.tolist(),overlap_conditioned_errors=overlap_errors,
                 epsilon=epsilon,tau_d=tau,max_rules=budget,sigma0=sigma0,scaler_mean=mu.tolist(),scaler_scale=scale.tolist(),
                 region=list(region),checkpoint_every=checkpoint_every,feature_names=NAMES)
    return dict(summary=summary,history=history,events=model.events,trajectory=trajectory,snapshots=snapshots,
                cards=cards,checkpoints=checkpoints,local_cards=local_cards,final_rules=model.readable_rules(NAMES,mu,scale))


def export(data,out,figures=True):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'history.csv',data['history']); write_csv(out/'events.csv',data['events'],['t','event','rule_ids','reason'])
    write_csv(out/'rule_trajectories.csv',data['trajectory'])
    for name,key in [('summary','summary'),('explanations','cards'),('snapshots','snapshots'),('checkpoints','checkpoints'),('local_cards','local_cards')]:
        (out/f'{name}.json').write_text(json.dumps(data[key],indent=2,allow_nan=False),encoding='utf-8')
    (out/'final_rules.txt').write_text('\n'.join(data['final_rules'])+'\n',encoding='utf-8')
    if figures:
        from plots import save_all
        save_all(data,out)


def run(n,seed,drift,budget,epsilon,tau,out,sigma0=.75,checkpoint_every=10):
    data=simulate(n,seed,drift,budget,epsilon,tau,sigma0,checkpoint_every); export(data,out)
    s=data['summary']; d=s['final_diagnostics']
    print(f"Illustrative prequential accuracy: {s['accuracy']:.2%} | Final rules: {s['final_rules']}/{budget}")
    print(f"Window coverage: {d['coverage']:.2%} | Violating pairs: {d['overlap']:.2%}")
    print('Structural events (online):',s['online_events'])
    print('Output:',Path(out).resolve())
    return s


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n',type=int,default=1800); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--drift',choices=DRIFTS,default='gradual'); p.add_argument('--budget',type=int,default=8)
    p.add_argument('--epsilon',type=float,default=.1); p.add_argument('--tau-d',type=float,default=.5)
    p.add_argument('--sigma0',type=float,default=.75); p.add_argument('--checkpoint-every',type=int,default=10)
    p.add_argument('--out',type=Path,default=Path('outputs')); a=p.parse_args()
    run(a.n,a.seed,a.drift,a.budget,a.epsilon,a.tau_d,a.out,a.sigma0,a.checkpoint_every)
