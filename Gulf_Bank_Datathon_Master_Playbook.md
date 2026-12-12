# Gulf Bank Datathon — Master Execution Playbook

**Team:** 4 people, including a mathematician with a statistics minor.  
**Objectives:** account-level credit early warning and transaction-level fraud triage.  
**Core principle:** maximize the official score with reproducible, leakage-safe, statistically defensible models rather than unnecessary complexity.

## 1. Competition-specific facts and open questions

The following facts are transcribed from the visible baseline screenshot, not independently verified against the complete participant manual. The manual, official scoring code and kit take precedence over every recommendation here.

| Item | Visible requirement / interpretation |
|---|---|
| Credit prediction unit | Account, not customer; aggregate customer information as features |
| Credit target | Reaches 90+ days past due at a month-end during the next six months; eligible accounts are not already 90+ DPD at the snapshot |
| Credit labels | Construct from historical monthly account records; use `kit.credit_labels` or reproduce its exact semantics |
| Local credit validation | Accounts alive at 30 November 2025 |
| Final credit snapshot | 31 May 2026 |
| Final credit training | Snapshots with known outcomes up to 30 November 2025 as indicated in the baseline; verify exact label availability and official constants |
| Credit submission | `credit_submission.csv`, `account_id`, `p_default`; probability in [0,1] |
| Fraud labels | `fraud_train_labels.csv` |
| Fraud restriction | Score each transaction using only information available at that transaction and earlier; no later transactions |
| Credit score | Baseline visibly references `score`, `ap_skill` and a loss-error component; inspect exact formula before optimizing |
| Files | Customers, accounts, monthly account history, card transactions, merchants |

**Do immediately:** read `Participant_Manual.docx`, `baseline/baseline.py`, `tools/`, `templates/` and `handover/`. Extract exact scoring formulas, official training cutoffs, eligibility criteria, fraud test IDs, submission schemas, robustness criteria, permitted data and AI tools. Do not invent definitions. In particular, determine whether credit loss scoring depends on exposure or balance, and how the official evaluator combines ranking and loss error.

## 2. Architecture

```mermaid
flowchart TD
    A[Customers] --> P[Point-in-time feature pipeline]
    B[Accounts] --> P
    C[Monthly account history] --> P
    D[Card transactions] --> P
    E[Merchants] --> P
    P --> F[Transaction features]
    P --> G[Account-month features]
    F --> H[Fraud classifier and anomaly features]
    G --> I[Credit logistic baseline and boosting challenger]
    H --> J[Official scoring and robustness tests]
    I --> J
    J --> K[Fraud submission]
    J --> L[Credit probability submission]
```

Keep the tasks separate. Financial distress is not evidence of fraud; a financially healthy customer may be a victim of fraud. Share historical feature infrastructure, not targets. Prefer risk ranking and human review over unsupported automatic adverse decisions.

## 3. Team ownership and interfaces

| Member | Owns | First deliverable | Final deliverable |
|---|---|---|---|
| 1: Data engineer / integration | Schema, keys, joins, caching, reproducibility, submission | Data inventory, safe base tables | Re-runnable pipeline, checked submissions |
| 2: Fraud specialist | Transaction features, fraud models, imbalance, anomaly scores | Baseline fraud predictions | Best validated fraud model |
| 3: Credit specialist | Label construction, account-month features, credit models | Baseline credit predictions | Calibrated six-month account risk model |
| 4: Mathematician / statistics | Validation, scoring analysis, robust statistics, uncertainty, calibration, stress testing | Frozen split definitions and shared evaluation script | Independent robustness report and model challenge |

The mathematician should not be relegated to slides or EDA. They own the evaluation protocol and can veto leaky experiments. Members 2 and 3 build task-specific features while member 1 builds shared joins, preventing a single engineering bottleneck. Member 4 also develops Bayesian merchant smoothing and robust trend features where useful.

Agree on shared contracts immediately: row keys, snapshot timestamps, target columns, feature availability rules, split IDs, scoring function, feature cache paths and prediction file format. Every experiment must use identical official validation IDs unless explicitly testing a different regime.

## 4. Eight-hour execution schedule (adjust to actual duration)

| Time | Data engineer | Fraud | Credit | Mathematician |
|---|---|---|---|---|
| 0–30 min | Inspect schemas, keys, sizes | Inspect fraud labels and time ranges | Inspect credit label builder | Read scoring and rules; freeze splits |
| 30–60 min | Safe minimal joins, Parquet | Raw-feature baseline | Official label construction, simple baseline | Reproduce official baseline scores |
| 1–2 h | Shared feature contracts | First CatBoost model | Logistic and first boosted model | Evaluation script, leakage audit |
| 2–4 h | Historical aggregations | Velocity, behavior, merchant features | DPD, payments, balances, utilization trends | Smoothing, robust features, fold analysis |
| 4–5 h | Integrate and cache features | Class weights, challenger | Trend ablations, challenger | Paired comparisons and drift |
| 5–6 h | Pipeline tests, missingness | Anomaly/graph features only if justified | Calibration and loss-score analysis | Stress tests, confidence intervals |
| 6–7 h | Submission dry run | Freeze selected model | Freeze selected model | Final independent evaluation |
| 7–8 h | Clean rerun, handover | Explain fraud results | Explain credit results | Robustness evidence, limitations |

**Gates:** end of hour 2: both tasks have runnable baselines; hour 4: core feature pipeline complete; hour 6: stop speculative experimentation; hour 7: submissions validated. Reserve time for a clean rerun. If behind schedule, drop anomaly ensembles, graph features, Optuna and dashboard before dropping validation.

## 5. Data architecture and leakage prevention

Likely relationship: customers 1:N accounts; accounts 1:N monthly history and transactions; merchants 1:N transactions. Verify actual keys, card/account mappings, joint ownership and effective dates. Never join monthly records to transactions on account ID alone: 12 months × 500 transactions would create 6,000 rows.

| Table | Grain |
|---|---|
| Customers | Customer or effective-dated customer record |
| Accounts | Account or effective-dated account record |
| Monthly history | Account × month-end |
| Card transactions | Transaction ID |
| Merchants | Merchant or effective-dated merchant record |
| Fraud matrix | One row per eligible transaction |
| Credit matrix | One row per eligible account × snapshot |

Audit row counts, unique keys, duplicate IDs, orphan foreign keys, missingness, invalid dates, amount sign conventions, currencies, credit limits, DPD values, product types and coverage by month. Distinguish missing from zero. Check join cardinality before and after each join. Do not drop eligible test rows just because history is missing.

**Point-in-time contract:** every feature must be available at the prediction timestamp, not merely have an event date earlier than it. Monthly snapshots may be published later than month-end; fraud confirmation labels may be delayed. Customer and merchant master data may contain later updates. If availability is unknown, document assumptions and exclude suspicious fields. Use strict prior history for rolling aggregates, and define tie handling for identical timestamps. Never aggregate future transactions even if they are supplied in the same file. Fit imputers, encoders, anomaly models, target statistics and calibrators on permitted training history only.

For credit, use eligible account-month snapshots and the official six-month outcome window. Exclude right-censored training observations as directed by the kit; do not treat an incomplete outcome window as a non-default. Follow the official handling of closures, missing months, cures and 90+ DPD at the snapshot. For temporal validation, training labels must have matured before the validation prediction date. Do not infer the local training cutoff from the final cutoff; inspect `kit.CREDIT_VALIDATION_TRAIN...` in the actual code.

## 6. Fraud feature engineering

Prioritize features available at the transaction timestamp. All examples are conditional on actual columns.

| Family | Features |
|---|---|
| Transaction | Amount, log amount, hour, weekday, channel, currency, merchant category |
| Velocity | Prior counts and sums over 5 min, 1 h, 24 h, 7 d; time since previous transaction; repeated amount/merchant |
| Personalized behavior | Historical median/mean/std, amount ratio, percentile, robust z-score, spending category deviation |
| Novelty | New merchant, category, device, IP, recipient or country where available |
| Merchant | Prior volume, unique accounts, amount norms, recent volume change, historical fraud risk |
| Account/customer | Account age, product, number of accounts, available balance/limit history, historical spending |
| Relationship | Accounts per merchant/device, merchants per account, spending concentration, prior shared-entity exposure |
| Anomaly | Isolation Forest, ECOD, COPOD scores; statistical deviations |
| Data quality | Missing flags, short-history indicators, unknown merchant/category |

Robust amount deviation: `0.6745 * (amount - historical_median) / historical_MAD`. Use a meaningful denominator floor or group fallback when MAD is zero; retain insufficient-history indicators. Compare against ordinary z-scores. Use log transforms or appropriate clipping fitted on training data, not indiscriminate outlier deletion.

### Bayesian merchant risk

`smoothed_rate = (historical_frauds + alpha * population_prior) / (historical_labeled_count + alpha)`.

The mathematician should tune prior strength on past folds; all counts use only labels known by the cutoff. Do not count unlabeled recent transactions as confirmed non-fraud. Example with 1% prior and alpha=100: merchant A (1 fraud / 2 labels) shrinks from 50% to 1.96%; merchant B (300/10000) shrinks from 3% to 2.98%. Use fallback priors for unseen merchants. Without confirmation timestamps, use a conservative delay or avoid label-derived features.

### Fraud model experiment ladder

1. Official baseline and simple logistic regression.
2. CatBoost or XGBoost on safe original features.
3. Add velocity and personalized spending features.
4. Add merchant statistics and smoothed historical risk.
5. Tune class weighting (see section 8).
6. Add anomaly scores with chronological out-of-sample training scores.
7. Add graph-inspired counts/relationships; avoid graph neural networks initially.
8. Train one challenger (XGBoost, CatBoost or LightGBM).
9. Blend only if it improves official scoring and robustness on past validation folds.

Use the official fraud metric as primary. Report average precision, precision, recall, false-positive rate, alerts per thousand and recall at a fixed alert budget. Do not optimize a hard threshold if the official submission requires rankings/probabilities unless it matters to business evaluation.

## 7. Credit early warning feature engineering

Prediction is six-month 90+ DPD risk at the account level. Do not use a 30-day delinquency proxy as the official target. Build one row per account-month snapshot; use customer-level aggregates as contextual features.

| Family | Features (if supported) |
|---|---|
| Delinquency | Current DPD, maximum DPD, prior late months, consecutive late months, months since last delinquency, worsening/cure transitions |
| Repayment | Payment / required payment, payment / balance, partial payments, minimum-payment frequency, payment trend |
| Utilization | Balance / credit limit, 1/3/6/12-month average/max, slope, volatility, change in limit |
| Debt | Balance growth, outstanding exposure across accounts, recent account openings, account age |
| Transactions | Recent spending totals, frequency, cash withdrawals, category shifts, declines, spend volatility |
| Financial stability | Observable income/cash inflows if genuinely provided; do not infer income from purchase data alone |
| Statistical trends | Lag differences, OLS slope, Theil–Sen slope, EWMA, rolling MAD, change-point flags |
| History coverage | Number of observed months, stale snapshot flag, missing payment/limit flags |

Utilization is undefined for zero/missing limits and may not apply to all products; use product-aware features and missing indicators. Use balance-weighted customer utilization when appropriate (sum balances / sum limits), not an arbitrary average across accounts. Avoid features that encode later collection or default status.

### Statistical early warnings

- EWMA: `s_t = lambda*x_t + (1-lambda)*s_(t-1)`; useful for recent deterioration.
- Theil–Sen: robust trend slope, compare against simple differences and OLS; require enough observations.
- CUSUM or `ruptures`: potential change-point features; calculate using past observations only. Prefer simple slopes when histories are short.
- Markov benchmark: estimate monthly transitions among current, 30, 60 and 90+ DPD states, including skipped states and cures. For six-month first-hit default probability, treat 90+ as absorbing for the first-hit calculation even if actual accounts can cure later. Estimate transitions from permitted historical cohorts. Test the memoryless assumption; do not presume this outperforms gradient boosting.

### Credit model experiment ladder

1. Official baseline (visible constant probability 0.03) and DPD-based rule.
2. Regularized logistic regression, with sensible imputation and encoding.
3. CatBoost on account-month features.
4. Add repayment, utilization and debt trajectories.
5. Add customer aggregates and prior transaction behavior.
6. Add robust trend features and transition signals.
7. Compare one challenger (LightGBM or XGBoost).
8. Calibrate on a separate, natural-prevalence historical period; compare uncalibrated and calibrated official scores.
9. Select the model balancing score, calibration, stability and interpretability. Refit according to official final training rules.

A model that ranks accounts well can still be poorly calibrated. The competition's loss-error component may make calibrated probabilities especially important. Inspect exact code rather than guessing its loss formula. If expected credit loss is discussed, `EL = PD × LGD × EAD` is a simplified concept, not a validated forecast without aligned horizon, exposure and loss-given-default data.

## 8. Cost-sensitive learning, anomaly detection and transfer learning

These were important suggestions in the original Reddit discussion. They are experiments, not guaranteed improvements.

### Increase misclassification penalties

Try class weighting before synthetic oversampling. XGBoost and LightGBM offer `scale_pos_weight`; CatBoost offers `class_weights` or `scale_pos_weight` (do not combine incompatible weighting options); scikit-learn logistic regression and random forests offer `class_weight`; PyTorch offers `BCEWithLogitsLoss(pos_weight=...)`. Choose weights using the official validation objective. For extreme imbalance, test modest weights such as 1, 5, 10, 50, 100, and larger values only when justified. The negative-to-positive ratio is a candidate, not a universal optimum. For credit, start without weighting because probability calibration and loss estimation may matter more than recall alone.

Training weights change what the model learns; threshold tuning changes the decision made from its scores. They are not equivalent. Undersampling and weighting can distort estimated probabilities: calibrate on held-out natural-prevalence data when probabilities matter.

For an operational fraud threshold, compare `C_FN * FN + C_FP * FP`, or a transaction-specific cost if actual loss and review costs are given. Avoid invented cost estimates except in explicitly hypothetical scenarios. If the official task is ranking, do not replace continuous scores with binary predictions.

### Learn normal behavior

Start with personalized statistics, then Isolation Forest, ECOD, COPOD or HBOS. Train on eligible historical normal observations (or a documented mostly-normal population if confirmed labels are unavailable), generate out-of-sample anomaly scores for model training, and use these as additional features in supervised boosting. An anomaly is not necessarily fraud. Do not call an uncalibrated anomaly score a fraud probability. Autoencoders are a stretch experiment; One-Class SVM and LOF may scale poorly.

### Transfer learning and fine-tuning

The second Reddit suggestion was to pretrain on an external dataset and fine-tune on the challenge dataset. Possible practice resources include IEEE-CIS, ULB credit-card fraud, PaySim and BankSim. Their feature spaces, labels, populations and transaction mechanisms differ substantially. ULB features are anonymized PCA components; PaySim and BankSim are simulated. External transfer is lower priority than exploiting the five provided files. Only attempt it if external data is explicitly permitted and feature/target alignment is credible. Compare against an identical from-scratch baseline to detect negative transfer. Neural encoders or continued boosting may be tested with compatible schemas; neither guarantees useful transfer. Never import external labels or data to the official environment without permission.

### Critical assessment of other techniques

| Technique | Priority | Reason |
|---|---|---|
| Leakage-safe validation | Essential | Without this, all scores are suspect |
| Behavioral and relational features | Essential | Strong domain-specific information |
| Logistic regression and boosted trees | Essential | Strong tabular benchmarks; credit interpretability |
| Cost-sensitive training | High for fraud | Cheap to test; watch false alarms and calibration |
| Bayesian smoothing | High if historical labels available | Stabilizes sparse entity risk estimates |
| Robust trend statistics | High for credit | Captures deterioration and reduces outlier sensitivity |
| Anomaly features | Medium | May complement supervised fraud signals |
| Graph-inspired aggregation | Medium | Useful if relationships exist; avoid heavy graph infrastructure |
| Ensembling | Medium | Only if complementary held-out errors improve results |
| Random undersampling / hard negative mining | Conditional | Useful for scale; retain representative negatives, validate on natural prevalence |
| Optuna | Conditional | Run a small focused search after features work; early stopping |
| SMOTE / SMOTENC | Low | Can create implausible transactions; never resample before splitting |
| Clustering | Low | Useful EDA; cluster membership is not a fraud label |
| PCA | Low | Can discard rare signals; removing features does not change class prevalence |
| Autoencoders / deep sequence models | Stretch | Higher implementation and validation cost |
| GANs / synthetic fraud | Avoid initially | Expensive to verify; may memorize or generate invalid examples |
| External transfer learning | Stretch | Domain mismatch and rules risk |
| GNNs, LLMs for prediction | Avoid initially | Complexity without evidence of better scores |

The Reddit author's reported 96% recall is not sufficient evidence of model quality: at their reported 1:47,500 imbalance, 100 frauds and 4,750,000 legitimate records with 96% recall and 0.1% FPR would produce 96 true alerts and 4,750 false alarms (1.98% precision). This is an illustration of the Reddit dataset, not a claim about Gulf Bank's prevalence.

## 9. Robustness framework — the team's differentiator

The mathematician owns the evaluation protocol. A high average score is insufficient: quantify out-of-time performance, uncertainty, calibration, subgroup behavior and software reliability. Check the actual rubric before assigning relative weights.

### 9.1 Temporal backtesting and leakage audit

- Reproduce the official local evaluation exactly, using its supplied IDs, dates and score function.
- Establish earlier rolling or expanding historical folds when possible. Keep the official holdout untouched for final model comparison; if iteratively tuning on it, acknowledge it is no longer independent and reserve another evaluation period if available.
- For credit, purge training snapshots whose six-month outcomes were not yet known at the evaluation date. For fraud, account for confirmation delays and historical feature availability. Keep natural validation class prevalence.
- Evaluate unseen customers and merchants separately when relevant; existing-customer prediction and cold-start prediction are different regimes.
- Use training-only preprocessing, chronological target encoding, and out-of-fold stacking. Never fit feature statistics on the combined train/test future data.
- Check for post-outcome fields, duplicated targets, IDs encoding outcomes, joins that multiply rows, and label leakage via merchant or account fraud counts.
- Perform a future-invariance test: adding or changing rows after a cutoff should not change features or predictions at that cutoff (with the fitted model held fixed).

### 9.2 Metrics and official score

| Metric | Fraud | Credit |
|---|---|---|
| Official score and components | Primary | Primary |
| Average precision / PR curve | Essential | Important, particularly when rare |
| ROC-AUC | Secondary | Useful |
| Precision, recall, FPR | Essential | Useful at defined intervention threshold |
| Recall at fixed alert budget | Essential if relevant | Useful if intervention capacity limited |
| Brier score / log loss | For probability outputs | Essential |
| Reliability plot, calibration slope/intercept | If probability output | Essential |
| Early warning lead time | Not generally relevant | Important where dates permit |
| Exposure-weighted performance | If actual costs available | If official score or business objective uses exposure |
| Worst period / subgroup score | Essential | Essential |

Report baseline prevalence and number of positive cases in each fold and subgroup. AP (average precision) and trapezoidal PR-AUC are not exactly the same; use the evaluator's definition. Accuracy alone is misleading. Do not change model selection to a different metric merely because it looks better.

### 9.3 Uncertainty and independent model challenge

Calculate 95% bootstrap intervals for important metrics and paired differences between models using the same resampled units. Cluster by customer when accounts/transactions are repeated; use time-block resampling when serial dependence matters. Document which dependency structure is addressed and how rare-positive resamples are handled. With very few positives, report uncertainty rather than overclaiming. Compare mean and worst-fold performance and fold variability. A narrower interval does not alone prove superior robustness. Prefer simpler models when gains are small or unstable.

### 9.4 Stress test matrix

| Test | Procedure | What to record |
|---|---|---|
| Missing features | Mask plausible 5%, 10%, 20% of selected inputs; also simulate whole-source outage | Score change, coverage, runtime |
| Stale monthly history | Use previous available snapshots | Credit score and calibration degradation |
| Unseen merchants/customers | Use naturally held-out entities | Cold-start performance and coverage |
| Sparse history | Evaluate new accounts and low transaction count cohorts | Score, false positives, fallback behavior |
| Amount outliers | Inject plausible extremes into held-out inputs | Score sensitivity; accuracy only if original labels remain meaningful |
| Unknown categories | Replace selected values with unseen categories | Pipeline resilience, score change |
| Prevalence shift | Reweight or resample held-out labels for sensitivity analysis | Precision, alert budget, calibration sensitivity |
| Financial deterioration | Construct plausible increases in utilization/decreases in payment | Directional risk response; no invented outcome labels |
| Data corruption | Duplicates, invalid keys/dates, zero limits, unexpected schema | Explicit error or documented safe fallback |
| Concentration | Evaluate dominant merchants/products and their exclusion | Dependence and subgroup performance |

Define acceptable degradation with the team before looking at results, based on official requirements and realistic operational tolerances. If those are unknown, report absolute and relative changes without presenting arbitrary thresholds as regulatory requirements. Preserve label meaning under perturbations; do not claim synthetic scenarios have real predictive accuracy without valid outcomes.

### 9.5 Calibration

Fit sigmoid/Platt or isotonic calibration on a separate chronological, naturally distributed validation period, not on the final test. Isotonic may overfit small rare-event samples. Compare Brier score, log loss, reliability plots, observed-vs-predicted default rates by risk band, and official loss-score component. For credit, ensure the probability refers to the six-month 90+ DPD event. Use a temporal out-of-fold calibration scheme if appropriate; default random CV can leak. Do not assume calibration always improves the official score.

### 9.6 Drift and stability

Compare feature and score distributions over time using missingness rates, quantiles, PSI, Jensen–Shannon divergence, Wasserstein distance or KS statistics. Compute observed event prevalence by month where labels have matured. Do not treat arbitrary PSI cutoffs or small p-values as proof of failure. Evaluate actual performance impact, calibration and subgroup changes. Study the Home Credit Credit Risk Model Stability competition for inspiration, but use Gulf Bank's own scoring formula.

### 9.7 Ablations, error analysis and fairness

Compare base features, behavior, merchant features, statistical features, anomaly scores and graph features on identical folds. Remove complexity that does not help. Investigate false positives and false negatives by fraud subtype if labels allow, product, merchant, history length, time and account age. Hard negative mining may retain informative legitimate examples; do it only within training folds. Avoid using protected demographic attributes or proxies for unjustified adverse decisions; audit demographic fairness where permitted, and report subgroup sample sizes and uncertainty. SHAP values describe model contributions, not causation. Credit scores should support review and proactive assistance, not automatically deny customers access to services.

### 9.8 Software robustness and reproducibility

Use `pytest` (and optionally Pandera) to test:

- Unique expected row keys and join cardinality; no missing or extra submission IDs.
- No future feature availability times; future-invariance checks for historical aggregates.
- Safe division for zero/missing credit limits and no infinite feature values.
- Unknown merchants and categories, missing customer history and empty inputs.
- Probabilities finite and within [0,1]; exact output columns, ordering and types as required.
- Repeatable training with fixed seeds, pinned dependencies and recorded configuration.
- Final official submission validator passes; do not silently fill missing predictions without understanding why they are missing.

Example validation pseudocode (adapt to real schema):

```python
assert features['transaction_id'].is_unique  # fraud only
assert (features['max_available_at'] <= features['prediction_at']).all()
assert np.isfinite(predictions).all()
assert ((predictions >= 0) & (predictions <= 1)).all()
assert set(submission_ids) == set(official_test_ids)
assert len(submission_ids) == len(set(submission_ids))
```

## 10. Experiment tracking and model selection

Use one shared CSV, SQLite database or MLflow if already set up. Minimal record:

```text
experiment_id,task,git_commit,feature_version,fold,train_cutoff,model,
parameters,seed,official_score,score_components,ap,roc_auc,brier,
precision,recall,fpr,n_positive,training_seconds,notes
```

Save predictions with IDs for paired comparisons and ensembling. Log failed experiments and leakage discoveries. Establish official baseline; improve feature groups incrementally; tune class weights; evaluate one challenger; blend only if validated. Keep final holdout separate from iterative tuning. For final training, use only the officially permitted training snapshots and labels. Avoid leaderboard overfitting. Reserve enough compute for reproducible final runs.

## 11. Technologies and practical setup

| Tool | Use | Priority |
|---|---|---|
| Python, NumPy, pandas | Core analysis | Essential |
| Polars, DuckDB, PyArrow, Parquet | Efficient joins, aggregations and caches | High |
| scikit-learn | Baselines, preprocessing, evaluation, calibration | Essential |
| CatBoost | Main tabular challenger, categorical data | High |
| XGBoost / LightGBM | Alternative gradient boosting | High; pick one initially |
| SciPy / statsmodels | Robust statistics, trend analysis | High for mathematician |
| PyOD | ECOD, COPOD, HBOS and anomaly features | Optional |
| ruptures | Change-point detection | Optional |
| SHAP | Model explanation | High for presentation |
| Optuna | Small hyperparameter search | Optional |
| pytest / Pandera | Pipeline and data contracts | High |
| Git, shared experiment CSV | Collaboration and reproducibility | Essential |
| Matplotlib / Plotly / Streamlit | Charts and optional dashboard | After core work |
| NetworkX | Small graph analysis | Conditional |

Avoid Spark, Kafka, Kubernetes, vector databases and complex infrastructure unless required. Inspect organizer-provided requirements and installed packages first. Do not change shared environments indiscriminately. If permitted, create a virtual environment and install only missing dependencies, starting with:

```bash
python -m pip install numpy pandas polars duckdb pyarrow scikit-learn catboost xgboost scipy statsmodels pytest
# Optional, only if needed:
python -m pip install lightgbm pyod ruptures shap optuna pandera plotly streamlit
```

Record working versions (`python -m pip freeze`) and available memory/CPU/GPU. Cache large features as Parquet; avoid repeatedly parsing CSVs. Use either Polars or DuckDB for large relational aggregates, not multiple redundant copies in memory. Test tiny samples before expensive runs. Do not use GPU by default unless it is available and speeds up your actual pipeline.

## 12. Repository and collaboration

Keep official files unchanged. Suggested working layout (adapt to the kit's actual handover requirements):

```text
gulfbank_ds_kit/
  AGENTS.md
  Participant_Manual.docx
  baseline/                 # official, read-only by convention
  data/                     # authorized raw data, never commit
  tools/                    # official scorer, do not edit
  templates/
  handover/
  work/
    src/
      data/{ingestion,validation,joins}.py
      features/{transactions,merchants,credit_history,statistical}.py
      models/{fraud,credit}.py
      evaluation/{splits,metrics,calibration,robustness}.py
    tests/
    configs/
    features/              # cached data; keep confidential
    artifacts/             # model files, predictions; keep confidential
    reports/
    experiments.csv
    README.md
```

Assign branches or separate files to each owner; integrate shared interfaces early. Avoid concurrent edits to the same files. Do not publish confidential data, outputs, customer IDs, credentials, or model artifacts in GitHub. Use an approved private collaboration mechanism. Record a single command or short sequence for the final clean run.

## 13. Working with ChatGPT/Codex in the remote environment

Your screenshot shows a browser-based remote VS Code workspace under `/home/jovyan/gulfbank_ds_kit`, with a JupyterLab tab. Ordinary chat cannot directly access the authenticated workspace. A coding agent can be useful if organizers authorize external AI and data handling. Local installation does not mean prompts/file context stay local: do not expose banking records, secrets or confidential code to an external service unless explicitly authorized. Avoid leaving personal authentication tokens on a shared competition server; follow organizers' security policy and sign out when finished.

### Remote Codex CLI (if installation and AI use are permitted)

Open Terminal → New Terminal in remote VS Code or JupyterLab. Check `node -v` and `npm -v`. If the environment permits npm and outbound access, commands discussed earlier were:

```bash
npm install -g @openai/codex
cd /home/jovyan/gulfbank_ds_kit
codex
# Alternative invocation if global installation is not allowed:
npx @openai/codex
# Device authentication, if supported and permitted:
codex login --device-auth
```

These commands were previously suggested, not executed or reverified here. Check the current official docs at https://developers.openai.com/codex/ and your environment policies. Do not bypass restricted mode, network restrictions or installation policies. The VS Code Codex extension may not work in browser-hosted code-server. ChatGPT Work may offer browser interaction but is not a substitute for authorized access to the remote environment.

### Suggested AGENTS.md

```markdown
# Agent instructions — Gulf Bank Datathon
You are assisting a four-person banking data science team with fraud triage and six-month account credit early warning.

- Read Participant_Manual.docx, baseline/baseline.py and official scoring tools first. Competition rules override all recommendations.
- Verify exact target, label maturity, allowed information, prediction cutoff, score formula and submission format. State uncertainty rather than inventing facts.
- Never use future transactions, future snapshots, post-outcome information or unavailable labels. Use point-in-time joins and frozen temporal splits.
- Do not expose raw banking data, IDs, secrets or confidential artifacts to unauthorized services. Do not download or upload them unless explicitly authorized.
- Keep official files and raw data unchanged. Write new code under approved working paths.
- Build working simple baselines for both tasks before complex features. Use the official scorer for every comparison.
- Prioritize reproducibility, calibration, robustness tests, uncertainty, drift analysis, ablations and explainability.
- Log every experiment and report failures. Do not fabricate metrics.
- Coordinate with team roles and avoid modifying another member's files unexpectedly.
- Do not submit final predictions or perform destructive actions without approval.
- Explain proposed changes, keep edits scoped, and run relevant tests.
```

Suggested first prompt:

> Read the official competition manual, baseline, schemas and scoring tools. Do not modify files yet. Produce DATATHON_PLAN.md containing exact target definitions, scoring formulas, training and prediction cutoffs, label availability, data relationships, leakage risks, robustness rubric, submission requirements and a four-person execution plan. Distinguish confirmed facts from assumptions. Identify the simplest runnable baseline for each task. Do not transmit raw customer records to unauthorized services.

## 14. Downloading the project to your laptop and working locally

**Only download files that the organizers explicitly permit you to move to a personal laptop.** If the banking datasets are restricted, develop with approved code and synthetic schemas locally and run training on the official server. A code-only archive can still contain confidential manuals, embedded notebook outputs, credentials or data in unexpected folders: inspect contents and clear sensitive outputs before export. Do not rely on exclusion patterns alone for confidentiality.

If full-project export is explicitly allowed, open a remote terminal:

```bash
cd /home/jovyan
ls -lah
# Full archive only when all included files are approved for export:
zip -r gulfbank_ds_kit.zip gulfbank_ds_kit \
  -x '*/.git/*' '*/__pycache__/*' '*/.ipynb_checkpoints/*'
# Alternative if zip is unavailable:
# tar -czf gulfbank_ds_kit.tar.gz gulfbank_ds_kit
```

For restricted data, prefer an explicit allowlist of approved, inspected code files rather than archiving the whole project. For example, after confirming these exact files are approved and contain no confidential material:

```bash
cd /home/jovyan
zip gulfbank_approved_code.zip gulfbank_ds_kit/baseline/baseline.py
unzip -l gulfbank_approved_code.zip
```

Open JupyterLab, navigate to the archive in the file browser, right-click → Download. The home directory must be accessible in its file browser; if not, use an approved accessible folder. Do not circumvent disabled downloads.

On your Mac, for an authorized full archive:

```bash
cd ~/Downloads
unzip gulfbank_ds_kit.zip
cd gulfbank_ds_kit
python3 -m venv .venv
source .venv/bin/activate
# Prefer organizer-provided requirements if present.
python -m pip install numpy pandas polars duckdb pyarrow scikit-learn catboost xgboost scipy pytest
code .  # or open folder from VS Code UI
```

Use local Codex CLI or IDE extension if authorized. Upload only approved code/results via JupyterLab's file upload feature. Keep official server as the final reproducibility and submission environment. Check package versions, paths, compute constraints and the official scorer before final handover. Never post data to public repositories or upload it to an AI service merely because it is stored on your laptop.

## 15. Presentation and handover

Structure the judge pitch around evidence, not the number of algorithms:

1. Business objectives: prioritize fraud reviews and predict six-month 90+ DPD risk early enough for repayment support.
2. Five-table relational architecture and point-in-time feature design.
3. Strong baselines, chosen features and ablation improvements using official scores.
4. Temporal backtests, worst-period performance, confidence intervals, stress tests and calibration.
5. Explainability: actual anonymized/approved examples, behavioral risk factors and credit trajectories.
6. Business actions: human fraud review, proactive repayment support, uncertainty flags and cold-start fallbacks.
7. Limitations: unavailable labels, delayed confirmations, missing data, external validity, fairness and score assumptions.
8. Reproducible handover: code, dependency versions, commands, validated submission files and test results.

Optional Streamlit/Plotly demo: show fraud review queue, credit risk bands, account history trends, model explanations, uncertainty and robustness charts. Use synthetic or approved anonymized examples. Do not invent achieved metrics. Clearly label any illustrative data. A dashboard is optional if it contributes to judging; never sacrifice a clean submission for UI polish.

## 16. Final checklist

- [ ] Manual and scoring code read; actual rules override this document.
- [ ] Official baseline reproduced for both tasks.
- [ ] Exact account-level six-month credit labels constructed correctly.
- [ ] Fraud features use only current and earlier information.
- [ ] Data export, external datasets and AI permissions confirmed.
- [ ] Join cardinality and point-in-time tests pass.
- [ ] Temporal folds and official validation IDs frozen.
- [ ] Both model baselines and feature ablations logged.
- [ ] Class weights and threshold choices validated, not guessed.
- [ ] Credit calibration and official loss-related metric checked.
- [ ] Drift, cold-start, missingness and stale-history tests documented.
- [ ] Uncertainty and subgroup metrics reported with sample sizes.
- [ ] All final IDs present once; predictions finite and schema correct.
- [ ] Final models trained only on permitted data with mature labels.
- [ ] Official submission validators pass and files match required naming.
- [ ] Reproducible clean run and handover commands documented.
- [ ] Presentation distinguishes measured results from hypothetical examples.

## 17. Learning resources

- [Reproducible Machine Learning for Credit Card Fraud Detection](https://fraud-detection-handbook.github.io/fraud-detection-handbook/) — temporal validation, feature engineering, imbalance.
- [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) — transaction modeling ideas.
- [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) — relational credit features.
- [Home Credit Credit Risk Model Stability](https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability) — temporal stability inspiration.
- [Feedzai Bank Account Fraud](https://github.com/feedzai/bank-account-fraud) — practice with imbalance and distribution shifts.
- [CatBoost](https://catboost.ai/docs/), [XGBoost](https://xgboost.readthedocs.io/), [LightGBM](https://lightgbm.readthedocs.io/) — tabular models.
- [DuckDB](https://duckdb.org/docs/), [Polars](https://docs.pola.rs/) — feature engineering.
- [scikit-learn calibration](https://scikit-learn.org/stable/modules/calibration.html), [PyOD](https://pyod.readthedocs.io/), [SHAP](https://shap.readthedocs.io/) — evaluation and explainability.
- [Original Reddit discussion](https://www.reddit.com/r/learnmachinelearning/comments/1g6jx90/trying_to_build_an_effective_fraud_detection/) — anecdotal fraud modeling suggestions.

## 18. Final decision hierarchy

**Do first:** read the rules, reproduce both baselines, freeze temporal validation, build safe joins and exact credit labels.  
**Do next:** behavioral transaction features and monthly repayment/utilization features; compare simple models and boosting.  
**Differentiate:** Bayesian smoothing, robust trends, calibrated probabilities, official-score decomposition, confidence intervals, stress tests and independent model challenge.  
**Only if justified:** anomaly features, graph aggregations, ensembling, focused tuning, transfer learning or dashboard.

This is a consolidated planning document, not an evaluated solution. The actual datasets, complete manual, scoring formulas, judging rubric, duration and export permissions have not been inspected here. The eight-hour schedule, feature availability, model choices and software paths are planning assumptions; the screenshot provides partial competition-specific evidence only. No model training or code execution against competition data has been performed.

---

# Appendix A — Original Reddit fraud playbook and implementation examples

The following earlier playbook is retained for completeness, including the original Reddit findings, cost-sensitive learning and transfer-learning suggestions, starter code, and optional experiments. It is a generic fraud reference, not the official Gulf Bank specification. The main plan above overrides its generic six-hour schedule, target assumptions and random-split examples. In particular, adapt all starter code to the competition's chronological split and label availability rules before use. The earlier code was not tested against competition files.

# Fraud Detection Datathon — Practical Playbook

Source: [r/learnmachinelearning discussion, October 18, 2024](https://www.reddit.com/r/learnmachinelearning/comments/1g6jx90/trying_to_build_an_effective_fraud_detection/). Part 1 summarizes the visible discussion; the remaining sections are practical extensions, not claims made by Reddit commenters. Some nested replies were not exposed in the retrieved page.

## 1. What the Reddit discussion teaches us

The author faced approximately one fraud per 47,500 legitimate records, with only 400–450 fraud examples. Earlier experiments on a public dataset with a ratio near 1:550 used logistic regression, XGBoost, random forests and SMOTE. Suspiciously good results after oversampling raised concerns about overfitting; this alone does not prove overfitting.

**Most important update:** The author later reported training a model to learn normal transaction behavior and identify deviations, achieving **96% recall**. The precise algorithm, precision, false-positive rate and validation protocol were not disclosed. This is anecdotal evidence, not a reproducible benchmark or promise of performance.

| Thread idea | What to do at a datathon |
|---|---|
| Learn normal behavior | Fit anomaly detectors on known legitimate transactions; score deviations. |
| Domain-specific feature engineering | Analyze fraud cases and create behavioral, geographic, amount and timing features. |
| Simple supervised models | Establish logistic regression and XGBoost baselines before deep learning. |
| Weighted cross-entropy | Give fraud examples greater training weight; tune rather than blindly use the full imbalance ratio. |
| Majority downsampling | Compare unmodified training data with sampled legitimate transactions. |
| Clustering / semi-supervised learning | Identify clusters enriched in fraud using training labels only. |
| Combine anomaly scores | Combine scaled residuals, percentiles or model scores from distinct behavioral signals. |
| PyOD | Try a collection of anomaly detection algorithms behind a consistent interface. |
| Autoencoders | Learn normal patterns; use reconstruction error as a risk feature. |
| Generative sequence modeling | Model expected future transactions from prior history; score improbable observations. |
| Synthetic data | SMOTE, conditional GANs, SDG-GAN, noise augmentation and latent-space bootstrap were proposed; all require careful validation. |
| Transfer learning | Pretrain on a compatible dataset and fine-tune on the target dataset, if rules allow. |
| Graph approaches | Explore linked accounts/devices/merchants; proposed but not demonstrated in the thread. |
| PCA | Optional dimensionality reduction; may discard rare fraud signals. Removing columns does NOT change class prevalence. |
| Metrics | Precision, recall, PR-AUC, recall at a minimum precision, and business-specific outcomes. |

The discussion emphasizes understanding the actual fraud mechanism over selecting an impressive algorithm. A commenter reported success with XGBoost and targeted features at a similar imbalance, but did not publish comparable scores.

### Two additional Reddit suggestions worth testing explicitly

1. **Increase the penalty for misclassification.** Revisit models already trained and penalize missed fraud (false negatives) more heavily than false positives. This is cost-sensitive learning; it can improve recall without changing the dataset, but may increase false alerts.
2. **Transfer learning and fine-tuning.** Train a model on another compatible fraud dataset, then fine-tune it on the competition dataset. This may help when labeled fraud examples are scarce, but domain mismatch can make performance worse.

## 2. Why extreme imbalance changes everything

At 1 fraud : 47,500 legitimate transactions, fraud prevalence is about 0.0021%. Predicting everything as legitimate yields about 99.9979% accuracy and zero fraud recall.

Hypothetical example with 100 frauds and 4,750,000 legitimate transactions: a detector with 96% recall and a 0.1% false-positive rate detects 96 frauds but falsely flags 4,750 legitimate transactions. Precision is only about 1.98%. Always report both recall and false alarms.

## 3. Technology stack (recommended extensions)

| Technology | Purpose | Priority |
|---|---|---|
| Python, Jupyter / Colab | Development and experiments | Essential |
| pandas, NumPy | Cleaning, features, numerical analysis | Essential |
| DuckDB, Polars, Parquet | Efficient processing of large transaction files | High for large data |
| scikit-learn | Splits, pipelines, baselines, Isolation Forest, metrics | Essential |
| XGBoost | Strong supervised tabular model, sample weighting | High |
| LightGBM | Efficient boosted trees on large tabular datasets | High |
| CatBoost | Useful when categorical columns dominate | High |
| PyOD | Isolation Forest, ECOD, HBOS, COPOD and other anomaly detectors | High |
| imbalanced-learn | Random undersampling, SMOTE, SMOTENC | Optional |
| Optuna | Hyperparameter search with a time budget | Optional |
| SHAP | Explain model feature contributions, not causal effects | High for presentation |
| Matplotlib, Plotly | PR curves, score distributions, visualizations | High |
| NetworkX | Simple graph features / shared-entity analysis | Conditional |
| PyTorch, PyTorch Geometric | Autoencoders, sequence models, graph neural networks | Stretch |
| Streamlit | Interactive fraud review dashboard | Optional demo |
| MLflow | Track experiments and artifacts | Optional |

Install a minimal environment (check competition restrictions and compatibility):

```bash
pip install pandas numpy scikit-learn xgboost lightgbm catboost pyod imbalanced-learn matplotlib shap
# Optional
pip install duckdb polars pyarrow optuna plotly streamlit networkx
```

## 4. Feature engineering — prioritize this

Use only information available at the prediction timestamp. These features depend on the columns provided; do not assume customer IDs or geography exist.

| Feature family | Examples |
|---|---|
| Amount | log1p(amount) for nonnegative amounts; round-number flag; amount relative to customer median; historical amount percentile |
| Velocity | Transactions in previous 5 min, 1 h, 24 h; total spent in trailing windows; repeated payment attempts |
| Time | Hour, weekday, time since previous transaction, unusual activity hour |
| Geographic | Distance from previous location, distance/time travel speed, country change, deviation from normal location |
| Device | New device, previous account/device frequency, number of accounts sharing device |
| Merchant | Historical transaction frequency, new merchant, category deviation |
| Customer | Account age, spending variability, new recipient, previous behavior |
| Network | Shared identifiers, node degree, connected-component size, unique counterparties |
| Data quality | Missing-value indicators, inconsistent fields, repeated transaction patterns |

Build rolling statistics from strictly earlier transactions, with deterministic handling of equal timestamps. Compute fraud-rate encodings using only past available labels or out-of-fold training labels; fraud reporting delays matter. Do not use chargeback resolution, investigation status or other post-event outcomes as features.

## 5. Model roadmap

### A. Baseline first
- Dummy classifier or prevalence-based score.
- Logistic regression with `class_weight='balanced'` as one trial, plus unweighted and smaller-weight variants.
- XGBoost, LightGBM or CatBoost with modest tree depth and early stopping when appropriate.
- Compare all models on the same validation data and competition metric.

### B. Handle imbalance
- Try original data first, followed by random majority undersampling and class weighting.
- For XGBoost, `scale_pos_weight = n_negative / n_positive` is a candidate, not necessarily optimal. Tune around smaller weights too; do not automatically combine it with equivalent sample weights.
- Preserve representative hard negatives, e.g. unusual legitimate transactions, if sampling.
- Apply sampling exclusively within the training partition/fold. Never oversample validation/test or before splitting.
- SMOTE can invent unrealistic combinations, particularly with IDs, categoricals and constrained monetary data. Use SMOTENC for suitable mixed features if experimenting.
- Weighted or resampled scores may not be calibrated probabilities. If probabilities matter, calibrate on separate representative labeled data; assess calibration on untouched data.

#### Practical experiment: increase the misclassification penalty

| Model | Technology / parameter |
|---|---|
| Logistic regression / random forest | scikit-learn `class_weight={0: 1, 1: w}` |
| XGBoost | `scale_pos_weight=w` |
| LightGBM | `scale_pos_weight=w` or `is_unbalance=True` (not both) |
| CatBoost | `class_weights=[1, w]` |
| Neural networks | PyTorch `BCEWithLogitsLoss(pos_weight=...)` |

Try weights such as 1, 10, 50, 100, 500, and the training imbalance ratio as a separate candidate. Keep the split and other parameters fixed initially. Compare average precision, recall at a fixed precision, false-positive counts and the official metric. These weights are starting points, not optimal settings. Also compare threshold tuning without retraining: changing the decision threshold is different from changing the training loss.

```python
from xgboost import XGBClassifier
from sklearn.metrics import average_precision_score

for w in [1, 10, 50, 100, 500]:
    model = XGBClassifier(scale_pos_weight=w, random_state=42,
                          n_estimators=200, max_depth=4)
    model.fit(X_train, y_train)
    scores = model.predict_proba(X_val)[:, 1]
    print(w, average_precision_score(y_val, scores))
```

If calibrated fraud probabilities and constant error costs are available, the theoretical cost-minimizing decision threshold is `C_FP / (C_FP + C_FN)`. Otherwise choose the threshold empirically on validation data according to the official metric or alert budget.

### C. Learn normal behavior
- Isolation Forest: efficient starting point for unusual tabular observations.
- ECOD / COPOD / HBOS (PyOD): quick distribution-based anomaly scores.
- Cluster with KMeans or another suitable algorithm; inspect fraud concentration using training labels and evaluate on held-out data.
- Fit regressors to expected transaction amounts or distances; turn residuals into percentile-based anomaly scores.
- Autoencoder: train on normal records, reconstruct features and use reconstruction error; scale numerical inputs and treat categories appropriately.
- One-Class SVM, LOF and deep models are optional; consider memory and runtime limits. Anomalies are not necessarily fraud.

### D. Combine models
Use a weighted average of comparable scores (e.g. percentiles derived from training/reference distributions), or train a supervised meta-model using out-of-fold predictions. Tune ensemble weights on validation data. Compare against standalone models; ensembles are not guaranteed to improve performance.

### E. Advanced experiments only if useful
- Graph: nodes are accounts/devices/merchants; edges are historical interactions. Start with degree and shared-entity features before GNNs. Construct graphs point-in-time and follow competition rules on test-data access.
- GAN / SDG-GAN: synthetic minority data generation; test fidelity, privacy, memorization and downstream performance on real holdout data. Few fraud examples make this risky.
- Sequence models: predict future transaction behavior or estimate likelihood conditional on history. Use simpler rolling features first.
- Transfer learning: only when domains, feature semantics and data permissions align.

#### Practical experiment: transfer learning from another fraud dataset

Candidate source datasets (subject to competition rules and feature compatibility): IEEE-CIS Fraud Detection, ULB Credit Card Fraud Detection, PaySim and BankSim. ULB uses anonymized PCA features, so direct transfer to unrelated raw transaction columns may not work. PaySim and BankSim are simulated; their patterns may differ from real fraud.

Workflow:
1. Check external-data permissions, licensing, feature meanings, label definitions and potential overlap with the target test set.
2. Align common features and preprocessing across the source and target domains; avoid treating unrelated anonymous columns as equivalent.
3. Pretrain a neural network on the source data using PyTorch or Keras. Alternatively, pretrain an autoencoder on compatible normal transactions.
4. Replace the classification head if needed, freeze the encoder initially, train on target training data, then optionally unfreeze and fine-tune with a smaller learning rate.
5. For compatible tree models, XGBoost supports continued training with `xgb_model=source_model`, and LightGBM supports `init_model`. This adds trees rather than updating neural-network-style weights; compare against training from scratch.
6. Evaluate target-only versus pretrained/fine-tuned models on exactly the same untouched target validation partition and metric. Reject transfer if it hurts performance (negative transfer).

Datathon priority: run cost-sensitive learning first because it is inexpensive. Attempt transfer learning only if a suitable external dataset is allowed and readily available. If schemas differ, prioritize target-domain behavioral features and normal-behavior pretraining instead.

## 6. Validation and metrics

Prefer chronological splits when predicting future fraud (oldest training, later validation, newest test). Account for label maturity. If no timestamps, use stratified splitting; if the goal is generalization to new entities, consider group splits. Keep an untouched final test set where feasible. Check that every evaluation partition has enough positives; a small count makes estimates noisy.

| Metric | Meaning / when to use |
|---|---|
| Precision | TP / (TP + FP); fraction of alerts that are true fraud |
| Recall | TP / (TP + FN); fraction of fraud detected |
| F1 | Harmonic mean of precision and recall |
| F-beta | Weigh recall more heavily when beta > 1 |
| Average precision (AP) | Threshold-independent precision-recall summary; random ranking baseline near prevalence |
| PR-AUC | Area under precision-recall curve; specify integration method (AP is not identical to trapezoidal PR-AUC) |
| ROC-AUC | Ranking quality; may appear strong despite unacceptable alert volume |
| Recall at fixed precision | Useful when minimum alert quality is required |
| Precision@K / Recall@K | Useful when analysts can review only K transactions |
| Expected cost | FP × false-alert cost + FN × missed-fraud cost, or transaction-specific costs |

Use the exact official metric for the leaderboard. Tune thresholds on validation only, not test. If the official submission requires probabilities or scores, do not submit binary predictions instead. Report confusion matrix and raw alert counts. If possible, use uncertainty estimates across multiple appropriate splits.

## 7. Starter code: supervised + anomaly baselines

This template assumes already-created, numeric, finite features in `X_train`, `X_val` and binary labels in `y_train`, `y_val`. Fit preprocessing on training only and adapt split, features, weights and metric to your actual dataset. Code is illustrative, not executed on competition data.

```python
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_recall_curve, classification_report
from xgboost import XGBClassifier

# Start with modest weighting; tune using the same validation metric.
ratio = (y_train == 0).sum() / (y_train == 1).sum()
model = XGBClassifier(n_estimators=300, max_depth=4,
                      learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.8,
                      scale_pos_weight=min(ratio, 100),
                      eval_metric='logloss', random_state=42)
model.fit(X_train, y_train)
supervised = model.predict_proba(X_val)[:, 1]

iso = IsolationForest(n_estimators=150, max_samples=4096,
                      random_state=42, n_jobs=-1)
iso.fit(X_train[y_train == 0])
anomaly = -iso.score_samples(X_val)  # Higher = more anomalous

for name, score in [('XGBoost', supervised), ('Isolation Forest', anomaly)]:
    print(name, 'AP:', average_precision_score(y_val, score))

# Illustrative validation threshold for F1. Choose your official metric instead.
p, r, thresholds = precision_recall_curve(y_val, supervised)
f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
threshold = thresholds[np.argmax(f1)]
print('Validation-selected threshold:', threshold)
print(classification_report(y_val, supervised >= threshold, zero_division=0))
# Evaluate the frozen model/threshold on an untouched test set if labels exist.
```

For millions of rows, consider column projection, Parquet, DuckDB/Polars, compact dtypes, and sampled training for expensive anomaly algorithms. Never discard positives simply to reduce memory without assessing impact.

## 8. Suggested six-hour datathon plan (adjust to event length)

| Time | Deliverable |
|---|---|
| 0–30 min | Read rules, official metric, target, submission schema; inspect class balance and leakage risks. |
| 30–75 min | Establish split, EDA, simple baseline and valid submission. |
| 75–165 min | Build customer/time/amount features; train boosted tree baseline. |
| 165–225 min | Try class weights, downsampling and Isolation Forest / PyOD. |
| 225–285 min | Compare models, tune thresholds or ensemble; optionally test transfer learning if compatible external data is ready. |
| 285–330 min | Final training/submission; check IDs, row count and output type. |
| 330–360 min | Prepare visuals, explanations and pitch. |

If working in a team: assign data/feature engineering, supervised models, anomaly/graph experiments, and evaluation/presentation; share one validation protocol and experiment log.

## 9. Judge-facing demo and pitch

A simple Streamlit dashboard can show ranked suspicious transactions, a score histogram, alert volume, model explanations and a threshold slider. Use synthetic/redacted data for public demos when necessary. Avoid calling raw anomaly scores fraud probabilities.

Pitch structure: problem and fraud prevalence → leakage-safe validation → meaningful behavioral features → model comparison → precision/recall and business impact → demo → limitations and next steps. If costs are unknown, present clearly labeled scenarios rather than invented savings.

## 10. Final checklist

- [ ] Read competition rules, allowed external data and scoring metric.
- [ ] Establish a reproducible validation split and baseline.
- [ ] Check class counts, duplicate rows, missing values and target leakage.
- [ ] Build point-in-time behavioral features.
- [ ] Compare unweighted/weighted tree models and an anomaly baseline.
- [ ] Sweep misclassification penalties and compare against threshold-only tuning.
- [ ] If external data is permitted and compatible, compare transfer learning against training from scratch.
- [ ] Keep validation/test prevalence natural; never resample them.
- [ ] Compare PR metrics and false positives, not accuracy alone.
- [ ] Tune thresholds only on validation, if required.
- [ ] Save seeds, configuration, feature schema and predictions.
- [ ] Check submission IDs, order, shape, missing scores and expected format.
- [ ] Explain limitations, drift and false-positive costs.

## 11. Learning resources and official documentation

Resources linked in the Reddit discussion:
- [Vincent Warmerdam — PyData keynote](https://www.youtube.com/watch?v=C9p7suS-NGk)
- [Calmcode — Model Mining](https://calmcode.io/course/model-mining/introduction)

Additional implementation references:
- [Microsoft Learn — Fraud detection tutorial](https://learn.microsoft.com/en-us/fabric/data-science/fraud-detection)
- [scikit-learn — Outlier and novelty detection](https://scikit-learn.org/stable/modules/outlier_detection.html)
- [scikit-learn — Model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [PyOD documentation](https://pyod.readthedocs.io/)
- [XGBoost documentation](https://xgboost.readthedocs.io/)
- [LightGBM documentation](https://lightgbm.readthedocs.io/)
- [CatBoost documentation](https://catboost.ai/docs/)
- [imbalanced-learn — Common pitfalls](https://imbalanced-learn.org/stable/common_pitfalls.html)
- [DuckDB documentation](https://duckdb.org/docs/)
- [SHAP documentation](https://shap.readthedocs.io/)
- [Streamlit documentation](https://docs.streamlit.io/)

**Default strategy:** engineered behavioral features + boosted trees + normal-behavior anomaly detection, with a leakage-safe split and the official competition metric. Only add complexity when it improves validated results.
