"""Educational reconstruction of IEFNN (Souza & Silva, IEEE Access, 2026).

Paper DOI: 10.1109/ACCESS.2026.3757206. Not the original experiment code.
Inputs should be scaled using bootstrap-only statistics. Binary labels: 0/1.
"""
from dataclasses import dataclass
import numpy as np

VAR_MIN = 1e-5
NUM = 1e-9


@dataclass
class Rule:
    id: int
    center: np.ndarray
    var: np.ndarray  # diagonal covariance, not standard deviation
    support: float = 1.0
    utility: float = 0.0


def bhattacharyya(a, b):
    """Diagonal Gaussian Bhattacharyya distance (paper Eqs. 19-21)."""
    v = (a.var + b.var) / 2
    return max(0.0, float(np.sum((a.center - b.center)**2 / v) / 8
               + .5 * np.sum(np.log(v) - .5*(np.log(a.var)+np.log(b.var)))))


def transform(a, w, beta=.5):
    """Paper Eq. 2, using the complemented relevance convention."""
    return np.minimum(np.minimum(np.maximum(1-w, a), np.maximum(w, beta)),
                      np.maximum(a, beta))


class IEFNN:
    """Compact binary IEFNN demo with persistent rule IDs and event logging.

    fit(X,y): labeled bootstrap. predict_one(x): no mutation.
    learn_one(x,y): update after label reveal. explain_one(x): pre-update card.
    Structural targets are monitored, not simultaneous mathematical guarantees.
    """
    def __init__(self, epsilon=.1, tau_d=.5, max_rules=20, merge_cap=1.,
                 rho=.02, sigma0=.75, psi=1., omega=100., gamma=.05,
                 q=1e-4, r=1e-2, shrink=.8, connector='OR', display_cutoff=.05):
        if not (0 < epsilon < 1 and tau_d >= 0 and max_rules >= 1
                and 0 < merge_cap <= 1 and 0 < psi <= 1 and omega > 0
                and 0 < rho <= 1 and 0 < gamma <= 1 and sigma0 > 0
                and q >= 0 and r > 0 and 0 < shrink < 1
                and connector in ('OR','AND') and 0 <= display_cutoff <= 1):
            raise ValueError('Invalid IEFNN parameters')
        self.epsilon, self.tau_d, self.max_rules = epsilon, tau_d, int(max_rules)
        self.merge_cap, self.rho, self.sigma0 = merge_cap, rho, sigma0
        self.psi, self.omega, self.gamma, self.q, self.r = psi, omega, gamma, q, r
        self.shrink, self.connector, self.display_cutoff = shrink, connector, display_cutoff
        self.rules = []

    def _record(self, kind, ids, reason=''):
        self.events.append(dict(t=self.t, event=kind, rule_ids=';'.join(map(str,ids)), reason=reason))

    def _add(self, x, var, support=1., reason='coverage'):
        rule = Rule(self.next_id, x.copy(), np.maximum(var, VAR_MIN), float(support))
        self.next_id += 1
        self.rules.append(rule)
        # Eq. 39-41 state bookkeeping, Section IV-E.
        v = self.V.mean(axis=0) if len(self.V) else np.zeros(2)
        self.V = np.vstack([self.V, v])
        n = len(self.rules)
        P = np.zeros((2, n, n))
        P[:, :-1, :-1] = self.P
        P[:, -1, -1] = self.omega
        self.P = P
        self._record('birth', [rule.id], reason)

    def _remove(self, j):
        self.rules.pop(j)
        self.V = np.delete(self.V, j, axis=0)
        self.P = np.delete(np.delete(self.P, j, axis=1), j, axis=2)

    def _pair(self):
        return min(((bhattacharyya(a,b),i,j) for i,a in enumerate(self.rules)
                    for j,b in enumerate(self.rules) if i<j), default=(np.inf,-1,-1))

    def _merge(self,i,j,reason):
        a,b = self.rules[i], self.rules[j]
        total = a.support+b.support
        f = a.support/total
        c = f*a.center+(1-f)*b.center
        v = np.maximum(f*(a.var+(a.center-c)**2)+(1-f)*(b.var+(b.center-c)**2), VAR_MIN)
        # Eq. 25, stable log-domain determinant (diagonal projection).
        log_cap = np.log(self.merge_cap)+np.logaddexp(np.log(a.var).sum(),np.log(b.var).sum())
        if np.log(v).sum() > log_cap+1e-12:
            return False
        self.V[i] = f*self.V[i]+(1-f)*self.V[j]
        a.center, a.var, a.support = c,v,total
        a.utility = f*a.utility+(1-f)*b.utility  # demo convention
        self._record('merge',[a.id,b.id],reason)
        self._remove(j)
        return True

    def _separate(self):
        for _ in range(max(4*self.max_rules,20)):
            d,i,j = self._pair()
            if d >= self.tau_d:
                return
            if not self._merge(i,j,'distinguishability'):
                for k in (i,j):
                    self.rules[k].var = np.maximum(self.shrink*self.rules[k].var,VAR_MIN)
                self._record('shrink',[self.rules[i].id,self.rules[j].id],'volume cap')
                return  # paper: one shrink, then stop this repair pass

    def _budget(self):
        while len(self.rules)>self.max_rules:
            _,i,j = self._pair()
            if not self._merge(i,j,'budget'):
                k = min(range(len(self.rules)),key=lambda k:self.rules[k].utility+1e-6*self.rules[k].support)
                self._record('prune',[self.rules[k].id],'budget')
                self._remove(k)

    def _geometry(self,x):
        centers = np.array([a.center for a in self.rules])
        var = np.array([a.var for a in self.rules])
        log_a = -.5*(x-centers)**2/var
        return np.exp(log_a), log_a.sum(axis=1)

    def _raw(self,x):
        a,_ = self._geometry(x)
        p = transform(a,self.weights)
        return p.max(axis=1) if self.connector=='OR' else p.min(axis=1)

    @staticmethod
    def _normalize(z):
        return z/z.sum() if z.sum()>1e-15 else np.full(len(z),1/len(z))

    def _update_eda(self,x):
        self.n += 1
        self.global_mean += (x-self.global_mean)/self.n
        self.global_sq += (float(x@x)-self.global_sq)/self.n

    def _radius(self):
        # ADPA-inspired assignment radius: sqrt(global total variance / 2).
        # Explicit demo choice, not a recovered adpa_global implementation.
        v = max(0.,self.global_sq-float(self.global_mean@self.global_mean))
        return np.sqrt(v/2) if v>VAR_MIN else self.sigma0

    def _birth(self,x,reason):
        # Section IV-C4: newborn covariance = sigma0^2 I.
        # The EDA radius remains only an assignment/novelty heuristic.
        self._add(x,np.full(self.d,self.sigma0**2),reason=reason)

    def _coverage_repair(self,x):
        _, logs = self._geometry(x)
        k = int(np.argmax(logs))  # nearest by Mahalanobis distance
        if logs[k] >= np.log(self.epsilon)-1e-12:
            return
        a = self.rules[k]
        alpha = max(1.,logs[k]/np.log(self.epsilon))  # Eqs. 17-18
        trial = Rule(a.id,a.center,a.var*alpha,a.support,a.utility)
        if all(bhattacharyya(trial,b)>=self.tau_d for j,b in enumerate(self.rules) if j!=k):
            a.var = trial.var
            self._record('dilate',[a.id],'coverage')
        else:
            self._birth(x,'coverage / dilation conflict')

    def _structure(self,x):
        self._update_eda(x)
        _, logs = self._geometry(x)
        if logs.max() < np.log(self.epsilon):
            self._coverage_repair(x)
        else:
            # ADPA-style density extrema and nearest-center radius test.
            # The article gives cumulative Euclidean EDA; the old MATLAB used Chebyshev.
            centers = np.array([a.center for a in self.rules])
            var = max(self.global_sq-float(self.global_mean@self.global_mean),NUM)
            density = lambda p: 1/(1+np.sum((p-self.global_mean)**2,axis=-1)/var)
            dc, dx = density(centers), density(x)
            dist = np.linalg.norm(centers-x,axis=1)
            k = int(dist.argmin())
            if dx>dc.max()+NUM or dx<dc.min()-NUM or dist[k]>self._radius():
                self._birth(x,'EDA novelty')
            else:
                a = self.rules[k]
                eta = 1/(a.support+1)
                delta = x-a.center
                a.center = a.center+eta*delta
                a.var = np.maximum((1-eta)*a.var+eta*delta*(x-a.center),VAR_MIN)
            self._coverage_repair(x)
        self._separate()
        _, logs = self._geometry(x)
        # Eq. 26-27 use Gaussian responsibilities, not null-unineuron firing.
        resp = self._normalize(np.exp(logs-logs.max()))
        for a,w in zip(self.rules,resp):
            a.utility = (1-self.rho)*a.utility+self.rho*w
            a.support += w
        self._budget()

    def _proxy(self):
        return (self.class_mean[0]-self.class_mean[1])**2/(self.class_var[0]+self.class_var[1]+NUM)

    def _weights(self):
        s = self.feature_state
        self.weights = (s-s.min())/(s.max()-s.min()+NUM)

    def _feature_update(self,x,y):
        old = self.class_mean[y].copy()
        self.class_mean[y] += self.gamma*(x-old)
        self.class_var[y] = np.maximum((1-self.gamma)*self.class_var[y]+self.gamma*(x-old)*(x-self.class_mean[y]),NUM)
        self.class_count[y] += 1
        gain = self.feature_P/(self.feature_P+self.r)
        self.feature_state += gain*(self._proxy()-self.feature_state)
        self.feature_P = (1-gain)*self.feature_P+self.q
        self._weights()

    def _brls(self,z,y):
        for k in range(2):
            P = self.P[k]
            pz = P@z
            denom = self.psi+z@pz
            if denom<=1e-12:
                continue
            gain = pz/denom
            self.V[:,k] += gain*(float(y==k)-z@self.V[:,k])
            P = (P-np.outer(gain,z@P))/self.psi
            self.P[k] = (P+P.T)/2

    def fit(self,X,y):
        """ADPA-style batch density ranking, then pseudo-inverse (Eq. 38)."""
        X,y = np.asarray(X,dtype=float),np.asarray(y)
        if X.ndim!=2 or len(X)<2 or not X.shape[1] or y.shape!=(len(X),) or not np.isfinite(X).all() or set(y.tolist())!={0,1}:
            raise ValueError('Require finite 2D bootstrap with both binary classes')
        y = y.astype(int)
        self.d = X.shape[1]
        self.rules,self.events,self.next_id = [],[],1
        self.t,self.n = len(X)-1,len(X)
        self.global_mean,self.global_sq = X.mean(axis=0),float(np.mean(np.sum(X**2,axis=1)))
        self.V,self.P = np.empty((0,2)),np.empty((2,0,0))
        # Density-distance walk over unique points (Section IV-C, Eqs. 7-13).
        # Bootstrap-only O(K^2) memory; no retained samples in online core.
        U,f = np.unique(X,axis=0,return_counts=True)
        D = np.maximum(np.sum(U**2,axis=1)[:,None]+np.sum(U**2,axis=1)[None,:]-2*U@U.T,0)
        density = f/np.maximum(D@f,NUM)
        available = np.ones(len(U),dtype=bool)
        k = int(density.argmax()); order = [k]; available[k]=False
        while available.any():
            k = int(np.argmin(np.where(available,D[k],np.inf)))
            order.append(k); available[k]=False
        ranked = density[order]
        peaks = [order[0]]+[order[i] for i in range(1,len(order)-1) if ranked[i]>=ranked[i-1] and ranked[i]>ranked[i+1]]
        if len(order)>1 and ranked[-1]>ranked[-2]: peaks.append(order[-1])
        C = U[peaks]
        idx = ((X[:,None,:]-C)**2).sum(axis=2).argmin(axis=1)
        keep = np.bincount(idx,minlength=len(C))>=2
        C = C[keep] if keep.any() else X.mean(axis=0)[None,:]
        idx = ((X[:,None,:]-C)**2).sum(axis=2).argmin(axis=1)
        for j in range(len(C)):
            group = X[idx==j]
            if len(group):
                self._add(group.mean(axis=0),group.var(axis=0) if len(group)>1 else np.full(self.d,self.sigma0**2),len(group),'bootstrap ADPA')
        self._separate(); self._budget()
        # Check bootstrap coverage once with the current structure; budget may conflict.
        for x in X:
            self._coverage_repair(x); self._separate(); self._budget()
        self.class_count = np.array([(y==k).sum() for k in range(2)])
        self.class_mean = np.array([X[y==k].mean(axis=0) for k in range(2)])
        self.class_var = np.array([X[y==k].var(axis=0,ddof=1) if self.class_count[k]>1 else np.full(self.d,NUM) for k in range(2)])
        self.class_var = np.maximum(self.class_var,NUM)
        self.feature_state,self.feature_P = self._proxy(),np.ones(self.d)
        self._weights()
        Z = np.array([self._raw(x) for x in X])
        self.V = np.linalg.pinv(Z)@np.eye(2)[y]
        self.P = np.repeat((self.omega*np.eye(len(self.rules)))[None,:,:],2,axis=0)
        return self

    def _check(self,x):
        if not self.rules: raise RuntimeError('Call fit first')
        x = np.asarray(x,dtype=float)
        if x.shape!=(self.d,) or not np.isfinite(x).all(): raise ValueError('Invalid observation')
        return x

    def predict_one(self,x):
        return int(np.argmax(self._normalize(self._raw(self._check(x)))@self.V))

    def learn_one(self,x,y):
        x = self._check(x)
        if y not in (0,1): raise ValueError('Binary labels must be 0/1')
        y = int(y); self.t += 1
        self._structure(x); self._feature_update(x,y); self._brls(self._raw(x),y)
        return self

    def matrices(self):
        """Raw distance, similarity and display distinguishability (Sec. VI-H)."""
        D = np.array([[bhattacharyya(a,b) for b in self.rules] for a in self.rules])
        return D,np.exp(-D),1-np.exp(-D)

    def diagnostics(self,X_window):
        X = np.asarray(X_window,dtype=float)
        if X.ndim!=2 or X.shape[1]!=self.d or not len(X): raise ValueError('Nonempty 2D diagnostic window required')
        coverage = float(np.mean([self._geometry(x)[1].max()>=np.log(self.epsilon)-1e-12 for x in X]))
        D,_,_ = self.matrices(); pairs = D[np.triu_indices(len(D),1)]
        return dict(coverage=coverage,overlap=float(np.mean(pairs<self.tau_d)) if len(pairs) else 0.,
                    min_distance=float(pairs.min()) if len(pairs) else None,
                    rules=len(self.rules),budget_occupancy=len(self.rules)/self.max_rules)

    def explain_one(self,x):
        """Exact additive contributions and conditional score variance (Eqs. 47-48)."""
        x = self._check(x); z = self._raw(x); r = self._normalize(z)
        scores = r@self.V; prediction = int(scores.argmax()); D,_,_ = self.matrices()
        a,logs = self._geometry(x)
        order = np.argsort(-r,kind='stable')
        return dict(prediction=prediction,scores=scores.tolist(),
                    conditional_score_variance=[max(0.,float(r@P@r)) for P in self.P],
                    conditional_score_variance_diagonal=[max(0.,float((r*r)@np.diag(P))) for P in self.P],
                    gaussian_coverage=float(np.exp(logs.max())),feature_weights=self.weights.tolist(),
                    top_two_distance=float(D[order[0],order[1]]) if len(order)>1 else None,
                    rules=[dict(id=self.rules[i].id,activation=float(z[i]),responsibility=float(r[i]),
                                consequent=self.V[i].tolist(),contribution=(r[i]*self.V[i]).tolist(),
                                membership=a[i].tolist()) for i in order])

    def readable_rules(self,feature_names=None,mean=None,scale=None,min_relevance=None):
        names = [f'x{i+1}' for i in range(self.d)] if feature_names is None else list(feature_names)
        mean = np.zeros(self.d) if mean is None else np.asarray(mean)
        scale = np.ones(self.d) if scale is None else np.asarray(scale)
        cutoff = self.display_cutoff if min_relevance is None else float(min_relevance)
        if not 0 <= cutoff <= 1:
            raise ValueError('min_relevance must be in [0,1]')
        if len(names)!=self.d or mean.shape!=(self.d,) or scale.shape!=(self.d,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale<=0).any():
            raise ValueError('Invalid feature names or scaler')
        result=[]
        for a,v in zip(self.rules,self.V):
            terms=[f'{name} is Gaussian(center={c:.3f}, sigma={s:.3f}, impact={w:.3f})'
                   for name,c,s,w in zip(names,a.center*scale+mean,np.sqrt(a.var)*scale,self.weights) if w>=cutoff]
            result.append(f'R{a.id}: IF '+f' {self.connector} '.join(terms or ['[all terms below display cutoff]'])+
                          f' THEN consequent coefficients=[{v[0]:.4f}, {v[1]:.4f}] (dominant class {int(v.argmax())})')
        return result
