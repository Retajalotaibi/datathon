# Notes for the organisers

Team name:

## What I built
Task 1 (credit): per-account features at the snapshot month-end (DPD history, repayment, utilisation, cross-account
and customer features, trend/runway features), XGBoost, separate models for current and already-late accounts
(work/credit_step1..8). Local check 0.6399.

Task 2 (fraud): point-in-time features (velocity, novelty, amount anomaly, device/merchant/country, smoothed fraud
rates from past labels with a 7-day lag) and XGBoost (work/fraud_step1..3).

## The new portfolio
It has a fraud pattern the training data never showed: contactless "tap bursts", one card paying at a different shop
every 3-5 minutes, each payment under ~25 KWD, 8-11 taps in an hour. In the main data no card ever has more than 5
earlier contactless taps in an hour, and those rows are never fraud, so the model scored the bursts as safe (it flagged
1 of ~1,000). We added a rule (work/fraud_rules.py): a contactless payment with 5 or more earlier contactless taps by
the same card in the past hour gets at least 0.40-0.45 (bigger amounts higher). The model keeps its confident alerts
(score >= 0.5) at the top. The rule never fires on the main portfolio, so the main ranking is unchanged.
We also removed a division by the file maximum, so every score uses only its own row and earlier transactions.
Category codes and label-based rates come from the original data only.

## What I used
pandas, numpy, xgboost, scikit-learn. Saved models: handover/work/credit_model_v8.pkl, handover/work/fraud_model.pkl.

## What limits this work
The rule level (0.40-0.45) is a judgement: there are no labels for the new fraud type, so it is not fitted.
It only catches a burst from its 6th tap. Some merchant/country volume features depend on portfolio size.

## How to run
`python predict.py DATA_DIR OUT_DIR`. Everything it needs is in this folder: handover/work (step scripts, saved
models, category codes, and fraud_features.parquet = the original labelled transactions used for the fraud rates)
and handover/tools (kit.py, ds_scoring.py).
