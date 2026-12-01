# 🧠 IEFNN — Interpretable Evolving Fuzzy Neural Network

### ε-Completeness · Distinguishability · Simplicity

**Explainable online learning under concept drift**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Version](https://img.shields.io/badge/version-0.2.0-26867A)](CHANGELOG.md)
[![IEEE Access](https://img.shields.io/badge/IEEE%20Access-2026-00629B)](https://doi.org/10.1109/ACCESS.2026.3757206)
[![Streamlit](https://img.shields.io/badge/Playground-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](app.py)

Welcome! This repository presents an **educational Python implementation** of IEFNN, an evolving neuro-fuzzy architecture for binary classification in nonstationary data streams. It combines autonomous data-driven fuzzification, interpretable fuzzy rules, adaptive feature relevance and recursive learning.

The main objective is to make the evolution of fuzzy knowledge inspectable: **what the model learns, how its rules change, and how those rules contribute to individual decisions.**
## Quick start

Python 3.10+ recommended. The core requires only NumPy; the CLI plots require Matplotlib. No data downloads are needed.

```bash
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

### Interactive playground

```bash
python -m pip install -r requirements-playground.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Adjust the coverage threshold, Bhattacharyya threshold, rule budget, initial standard deviation, sample count and drift scenario; press **Run experiment** to train on the selected synthetic stream. Use the checkpoint slider to inspect actual stored rule states. The app has six tabs:

| View | What you can inspect |
|---|---|
| Predictive performance | Rolling / cumulative accuracy, standard confusion and overlap-conditioned errors |
| Rule evolution | Persistent IDs, rule trajectories, readable IF–THEN rules, structural event log |
| Fuzzy memberships | Gaussian curves by feature, at a chosen checkpoint or across three phases |
| Feature relevance | BDB-K impacts across the stream |
| Structural interpretability | Coverage, violating-pair fraction, budget occupancy and three rule matrices |
| Local explanations | Pre-update scores, responsibilities, contributions and BRLS conditional variances |

The app is optional. Its syntax has been checked; interactive Streamlit execution requires the optional dependency, which was unavailable in the build environment. The shared simulation, exports, plots and unit tests were executed independently.

## Example: from sensor A to sensor B

The default synthetic stream has 1,800 observations (300 bootstrap, 1,500 test-then-train), three features, seed 42, and an eight-rule budget to keep the visualizations compact. The gradual transition runs from index 720 to 1080 (zero-based). The label initially depends on `sensor_A` and subsequently on `sensor_B`; the third feature is irrelevant, and one input region also moves. Labels have 3% random noise by design. The known transition is used for plotting only, never by the learner. Standardization is fitted exclusively on the bootstrap.

| Metric | Default demo run |
|---|---:|
| Cumulative prequential accuracy | 92.4% |
| Last 100 observations | 97.0% |
| Final rule count | 8 / 8 |
| Final 200-sample window coverage | 100% |
| Final violating-pair fraction | 0% |
| Minimum final raw Bhattacharyya distance | 0.56045 |

These values are a single toy run, not the published benchmark results. Online events include 430 births, 348 merges, 82 prunes and 11 dilations. A bounded rule count does not establish stable rule identities or simultaneous feasibility of the structural targets.

![Rolling and cumulative prequential accuracy](example_output/accuracy.png)

### 1 · Feature relevance changes under drift

![Feature impacts](example_output/feature_impacts.png)

At the before/during/after checkpoints (719, 900, 1180), the global BDB-K weight of sensor B increases from 0.004 to 0.478 to 1.000, while sensor A loses relevance after the transition. These are relative separability weights, not probabilities or causal attributions.

### 2 · Evolving Gaussian premises

![Membership evolution for sensor B](example_output/memberships_sensor_B.png)

Each curve corresponds to a real rule in the selected post-update state. Centers and standard deviations are displayed in original feature units. Colors identify rules consistently within the figure. Overlap between one-dimensional membership projections does not necessarily mean violation of multivariate Bhattacharyya separation.

### 3 · Follow the knowledge in a persistent rule

Four rules (R9, R14, R37 and R72) survive all three phase checkpoints in the bundled run. R37 is an especially instructive example, because its dominant class switches from 1 to 0 even though its identity persists:

| Phase | t | Dominant class | Signed coefficient margin (v1 − v0) |
|---|---:|---:|---:|
| Before | 719 | 1 | +0.3039 |
| During | 900 | 1 | +0.0432 |
| After | 1180 | 0 | −0.1196 |

![Persistent rule R37](example_output/persistent_rule.png)

The example plot selects a persistent class-changing rule when one exists; otherwise it selects the longest sampled lifetime. Rule IDs survive ordinary updates and the surviving side of a merge. A rule's dominant class is not necessarily the prediction of the full network. A margin is a coefficient difference, not confidence. Small-premise class flips (raw Bhattacharyya change < 0.05 across consecutive stored checkpoints) are inspection markers, not drift detectors. Diagnostic sampling can miss transient changes between checkpoints.

### 4 · Completeness, distinguishability and simplicity

![Structural indices](example_output/structural_indices.png)

![Rule matrices after drift](example_output/matrices_after.png)

`I_epsilon` is empirical coverage of the supplied window by current post-update premises; `I_overlap` is the fraction of all unordered rule pairs with raw Bhattacharyya distance below the threshold; `L/Lmax` is budget occupancy (not a score increasing with simplicity). The displays use Gaussian similarity `exp(-DB)` and distinguishability `1-exp(-DB)`. The third matrix uses an explicitly chosen demo metric, `1/(1+||vi-vj||₂)`, to visualize coefficient similarity; it is not claimed to recover the exact paper consistency formula. Threshold checks always use raw Bhattacharyya distance.

### 5 · Explain individual decisions

![Local explanation](example_output/local_explanation.png)

Every rule contributes `responsibility * consequent` to the class scores. The chart shows only the top five rules; all rules are retained in the JSON and sum to the full scores. Conditional BRLS score variance is evaluated using `rᵀ Pk r`; the diagonal approximation is also reported. Neither quantity is calibrated classification confidence. The overlap-conditioned confusion matrix (Eq. 43) accumulates weighted errors only when the two most responsible rules violate the separation threshold; this is not causal evidence. In this example it is zero despite 114 classification errors.

## Use IEFNN on your own binary stream

```python
import numpy as np
from iefnn import IEFNN
from demo import make_stream

X, y, _ = make_stream(n=1800, seed=42)
X0, y0 = X[:300], y[:300]
mean = X0.mean(axis=0)
scale = X0.std(axis=0)
scale[scale < 1e-9] = 1.0

model = IEFNN(epsilon=0.1, tau_d=0.5, max_rules=20, sigma0=0.75)
model.fit((X0 - mean) / scale, y0)

for x, label in zip(X[300:], y[300:]):
    x = (x - mean) / scale
    prediction = model.predict_one(x)  # test before revealing label
    card = model.explain_one(x)        # optional, same pre-update state
    model.learn_one(x, int(label))    # then update the model

print(model.diagnostics((X[-200:] - mean) / scale))
print('\n'.join(model.readable_rules(
    ['sensor_A', 'sensor_B', 'noise'], mean, scale, min_relevance=0.05)))
```

Feature terms below 0.05 are omitted from the readable display only; all dimensions remain in the model. Scores and consequent coefficients are unconstrained least-squares quantities, not probabilities.

Try different scenarios from the CLI:

```bash
python demo.py --drift abrupt --budget 5 --out outputs_abrupt
python demo.py --drift static --out outputs_static
python demo.py --drift recurring --out outputs_recurring
python demo.py --drift gradual --budget 20 --epsilon 0.1 --tau-d 0.5 --sigma0 0.75 --out outputs_budget20
```

## Architecture and equation mapping

| Component | Paper | Python |
|---|---|---|
| Diagonal Gaussian premise | (1), (14) | `IEFNN._geometry` |
| Relevance transform; OR null-unineuron | (2), (3) | `transform`, `_raw` |
| Normalized responsibilities and scores | (4), (5) | `predict_one`, `explain_one` |
| Readable fuzzy rules | (6) | `readable_rules`, `readable_snapshot` |
| EDA statistics and density | (7)–(13) | `fit`, `_update_eda`, `_structure` |
| Coverage and minimum scalar dilation | (15)–(18) | `_coverage_repair` |
| Bhattacharyya distance; merge and cap | (19)–(25) | `bhattacharyya`, `_merge`, `_separate` |
| Utility and support; budget pruning | (26), (27) | `_structure`, `_budget` |
| Structural monitoring | (28), Section IV-C5 | `diagnostics` |
| Fixed isotropic covariance for births | Section IV-C4 | `_birth` |
| Binary BDB-K feature impacts | (29)–(37) | `_proxy`, `_feature_update`, `_weights` |
| Pseudoinverse; recursive consequent update | (38)–(41) | `fit`, `_brls` |
| Overlap-conditioned errors | (43) | `simulate` |
| Local explanation and conditional variance | (47), (48) | `explain_one` |
| Historical rule-state views | Section VI-H | `interpretability.py`, `plots.py` |

The online sequence follows Algorithm 1: predict with the existing state, reveal the label, update EDA and structure, repair separation, update utilities, enforce the budget, update feature impacts, then adapt consequents with raw activations. Normalized activations are used for scoring and explanation, not for BRLS. Birth/merge/prune keep the consequent and covariance dimensions aligned. A newborn consequent is the existing mean, with zero cross-covariance and diagonal prior `omega`; merging averages consequent rows by support and removes the non-surviving covariance row/column.

## Reconstruction choices and limits

- **Birth covariance (v0.2):** `sigma0² I`, as described in Section IV-C4. The EDA radius `sqrt((E[||x||²] - ||E[x]||²)/2)` remains an assignment/novelty heuristic, not the newborn variance. Sigma0 = 0.75 is an explicit demo setting.
- The paper does not specify every original ADPA/EDA operational detail. Bootstrap uses a Euclidean density-distance walk over unique points with frequency weighting, local density peaks, nearest-center assignments and singleton filtering. The full granularity-based offline mode filtering of source ADP is not replicated. Online novelty uses density extrema and nearest-center distance. The assigned premise uses support-based incremental mean/variance adaptation. These are explicit demo choices informed by the paper and historical ADPA, not recovered original `adpa_global` code. Bootstrap uses a single coverage-repair pass.
- The diagonal projection of merged covariance is used for the volume check; merging utilities uses a support-weighted mean. If a distinguishability merge violates the cap, both variances are multiplied by 0.8 (demo choice), floored and the repair pass stops. The default connector is the article's executed OR case with beta=0.5; optional `AND` is a crisp alternative, not arbitrary ordinal-sum operators.
- Core defaults use epsilon 0.1, tau_d 0.5, max_rules 20, psi 1, omega 100, gamma 0.05, Q 1e-4, R 1e-2, rho 0.02. The demo CLI overrides the budget to eight. No automatic drift detector or parameter tuning is implemented. Full derived change indices (44–46) and counterfactuals (49–50) are not implemented.
- No past samples are kept by online premise or consequent learning. The demonstration uses a bounded 200-observation diagnostic window and accumulates logs, cards, and trajectories for inspection. Logs and offline initialization are not constant-memory. All bootstrap events share the bootstrap-end index; online events have actual observation indices.
- The budget is enforced after each update, whereas coverage and distinguishability can conflict with one another or the budget. The synthetic demonstration and unit tests do not establish benchmark superiority, human interpretability or arbitrary-stream robustness.

## Files and outputs

| File | Purpose |
|---|---|
| `iefnn.py` | Core incremental binary learner |
| `interpretability.py` | Snapshot, rule display and temporal diagnostic helpers |
| `demo.py` | Synthetic stream, prequential simulation and exports |
| `plots.py` | Matplotlib visualization helpers |
| `app.py` | Optional Streamlit playground |
| `tests/` | Unit and diagnostic tests |
| `example_output/` | Actual default run (plots and numerical diagnostics) |

`python demo.py` writes plots and numerical results into `outputs/`. `history.csv`, `events.csv`, `rule_trajectories.csv`, `snapshots.json`, `checkpoints.json`, `explanations.json`, `local_cards.json`, `summary.json` and `final_rules.txt` can be used without Streamlit. Pre-update cards and post-update snapshots are separate by design. The playground can export numerical diagnostics as a ZIP without rerunning training.

## Citation

Please cite the paper when referring to the IEFNN method. For the underlying ADPA method, see X. Gu, P. Angelov and J. Principe, “A Method for Autonomous Data Partitioning,” *Information Sciences*, 2018, [DOI: 10.1016/j.ins.2018.05.030](https://doi.org/10.1016/j.ins.2018.05.030).

```bibtex
@article{souza2026iefnn,
  author = {Souza, Paulo Vitor Campos de and Silva, Alisson Marques da},
  title = {IEFNN: Interpretable Evolving Neuro-Fuzzy Learning with $\epsilon$-Completeness, Distinguishability, and Simplicity},
  journal = {IEEE Access},
  year = {2026},
  doi = {10.1109/ACCESS.2026.3757206}
}
```

## Licensing

No software license has been assigned to this draft repository. Before public release, the repository owner should select a license and confirm the rights to release the reconstruction. The paper's CC BY 4.0 notice does not automatically grant a license to unrelated source code. No third-party ADP, SODA, ADD or historical MATLAB source archive is redistributed here.
