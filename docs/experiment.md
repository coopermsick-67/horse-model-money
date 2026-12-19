# Reproducible historical comparison

For permitted data only. The included Python utility is separate from the hosted market calculator. It is designed for a research request with an available Python executor. Use scripts/research.py and scripts/test_research.py relative to this skill. If a cloud resource is not directly executable, use the skill reader to materialize those two files in scratch. Never accept executable model objects or code from a dataset.

## Two table input

Use UTF-8 CSV with headers or one JSON record per line in .jsonl files. Preserve identifiers as strings. Each file has one row for each actual starter, with an exact one-to-one match on race and horse. Require stable horse IDs, race IDs and unambiguous, uncoupled betting interests. One jurisdiction, discipline, comparable price type, feature scale and predeclared time horizon per experiment. Use only standard, fully observed races with three to 32 starters, no ties or field changes. Maintain the full exclusion log outside the fit and disclose it.

- cards.csv requires race, horse, program, track, jurisdiction, discipline, post, cutoff, observed, collected, odds, source, field, surface, metres, race_class. Optional published timestamp. Odds here are gross decimal returns. Use one observed board per race. Pre-race numeric features must have been available no later than collected. Set this to the latest actual relevant collection time. Store a source manifest mapping each feature and runner to its permitted input and known timestamps. Source identifies that manifest. Confirm point-in-time provenance before starting.
- Add at least one usable numeric feature from speed, peak, trend, volatility, early, late, days_off, career_starts, surface_fit, distance_fit, gate, weight, age, form, class_change, workout, trainer_rate, jockey_rate, pair_rate, familiarity, margin and trouble. A blank is missing. Use only earlier starts for form, workout and connection histories. Document definitions, units, smoothing and peer cohorts. Do not use final odds in place of the observed board.
- results.csv requires race, horse, off, finish, official_at, result_source, event. Only event standard is eligible for this experiment. Enter official integer places, actual off and the time a verified result became available. Never splice a later revision into an earlier as-of training set.
- All timestamps include T and an explicit offset or Z. Leave a gap between windows if a prior result is not yet official before the next begins. Normalize provider IDs and verify publication, scratches, cutoffs, duplicate names and feature times independently. The software validates shape, times, participant sets and positions. It cannot detect misrepresented provenance.

## Run

Tested with Python 3.12, pandas 2.2.3, NumPy 2.3.5, SciPy 1.17.0. Optional comparison uses CatBoost 1.2.10, LightGBM 4.7.0 and XGBoost CPU 3.4.1. Use the available libraries. Never label a missing candidate as tested.

~~~sh
python3 scripts/test_research.py --trees
python3 scripts/research.py cards.csv results.csv validation.json --trees
~~~

The smoke test is wholly fictional. The model script uses distinct UTC forecast dates in chronological order. The first 55% fit a regularized conditional logit and the optional grouped rankers. Input scaling and median imputation with missing indicators use that period alone. The next 15% estimate score scales, a nonnegative mixture and separate position powers. The next 15% choose the simplest winning candidate by win log loss and retain each minor-place adjustment only for an improvement in conditional loss. The final 15% remain outside model selection. Equal and unaltered market predictions remain eligible. Feature order is fixed. For expanding-window checks rerun validation on successively longer development prefixes excluding the reserved final dates. Compare repeated periods transparently.

Freeze features, settings, eligibility and the final race IDs before using --final with a new report filename. This opens the final test once and requires 1,000 races as a conservative engineering guardrail, never as a guarantee. An exclusive file beside the results keeps a local record by holdout race IDs. Retain this file and maintain the same holdout register across machines. Do not tune on the final metrics or retry with different models. Report the sample and paired race-bootstrap interval on log loss relative to market. Negative differences favor the candidate. Inspect joint loss relative to the same win estimates under unmodified Harville. Examine the per-race rows for subgroup weaknesses. Store the results, source manifest, data digest, environment, version and any exclusions together. No profitability is inferred.

These scripts compare models. They do not save production weights or deploy a winner. A new validated release would require independent prospective testing, sufficient data per jurisdiction, calibrated probabilities, reproducible parameters and monitoring. Keep the hosted benchmark unchanged until then.
