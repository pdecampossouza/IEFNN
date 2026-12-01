"""Inspectable rule-state snapshots and diagnostics for the IEFNN demo.

This module does not train the model. Snapshot storage is optional diagnostic
history, separate from the model's incremental sufficient statistics.
"""
import numpy as np
from iefnn import Rule, bhattacharyya


def consequent_consistency(V):
    """Demo display metric: 1/(1 + Euclidean distance of consequent rows).

    This is a bounded coefficient-similarity display, not a probability,
    causal measure, or a recovered formula for the paper's consistency panel.
    """
    V = np.asarray(V, dtype=float)
    return 1/(1+np.linalg.norm(V[:,None,:]-V[None,:,:], axis=2))


def snapshot(model, names, mean, scale):
    """Independent, JSON-ready POST-update state (original input units)."""
    D, S, B = model.matrices()
    return dict(t=model.t, rule_ids=[a.id for a in model.rules],
                raw_distance=D.tolist(), similarity=S.tolist(),
                display_distinguishability=B.tolist(),
                consequent_consistency=consequent_consistency(model.V).tolist(),
                feature_weights=model.weights.tolist(),
                feature_names=list(names), connector=model.connector,
                rules=model.readable_rules(names,mean,scale),
                premises=[dict(id=a.id, center=(a.center*scale+mean).tolist(),
                               sigma=(np.sqrt(a.var)*scale).tolist(),
                               center_scaled=a.center.tolist(), var_scaled=a.var.tolist(),
                               support=a.support, utility=a.utility,
                               consequent=v.tolist(), dominant_class=int(v.argmax()),
                               margin=float(v[1]-v[0])) for a,v in zip(model.rules, model.V)])


def readable_snapshot(s, cutoff=.05):
    """Render historical rules without altering their memberships or weights."""
    if not 0<=cutoff<=1: raise ValueError('Cutoff must be in [0,1]')
    result=[]
    for r in s['premises']:
        terms=[f'{name} is Gaussian(center={c:.3f}, sigma={sd:.3f}, impact={w:.3f})'
               for name,c,sd,w in zip(s['feature_names'],r['center'],r['sigma'],s['feature_weights']) if w>=cutoff]
        v=r['consequent']
        result.append(f"R{r['id']}: IF "+f" {s['connector']} ".join(terms or ['[all terms below display cutoff]'])+
                      f" THEN coefficients=[{v[0]:.4f}, {v[1]:.4f}] (dominant class {r['dominant_class']}; signed margin {r['margin']:.4f})")
    return result


def trajectory_rows(s, previous=None):
    """Track persistent IDs; differences compare consecutive stored checkpoints.

    Small-premise class flips (DB < .05) are optional inspection markers only.
    New rules have undefined premise change, not zero change.
    """
    prev={r['id']:r for r in previous['premises']} if previous else {}
    for r in s['premises']:
        old=prev.get(r['id']); change=None; flip=None; small_flip=None
        if old is not None:
            a,b=[Rule(x['id'],np.array(x['center_scaled']),np.array(x['var_scaled'])) for x in (old,r)]
            change=bhattacharyya(a,b)
            flip=int(r['dominant_class']!=old['dominant_class'])
            small_flip=int(flip and change<.05)
        yield dict(t=s['t'],rule_id=r['id'],dominant_class=r['dominant_class'],margin=r['margin'],
                   consequent_0=r['consequent'][0],consequent_1=r['consequent'][1],support=r['support'],utility=r['utility'],
                   premise_change_db=change,class_flip=flip,small_premise_class_flip=small_flip,
                   **{f'center_{name}':v for name,v in zip(s['feature_names'],r['center'])},
                   **{f'sigma_{name}':v for name,v in zip(s['feature_names'],r['sigma'])},
                   **{f'weight_{name}':v for name,v in zip(s['feature_names'],s['feature_weights'])})


def membership_curve(center, sigma, x):
    return np.exp(-.5*((np.asarray(x)-center)/sigma)**2)
