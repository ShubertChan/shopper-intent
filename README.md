# Shopper intent from browsing behaviour

**Will the model that wins in October also rank purchases best in November and December?** A 16-unit neural network won on October validation data. On the next two months, logistic regression ranked sessions better, while the neural network made fewer false positive predictions at its selected threshold.

![Validation and test average precision, plus the selected network's scores by month](reports/comparison.svg)

This project implements logistic regression and a one-hidden-layer neural network in NumPy. It uses completed session summaries from an online shop. The prediction target is whether a session ended in a purchase. Full-session counts are unavailable at the start of a visit, so this benchmark does not establish live conversion forecasting performance.

## Reproduce the experiment

Use Python 3.12 in a fresh virtual environment. Run the following commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python train.py
python predict.py example.json
python plot.py
```

The first training run downloads the UCI archive, verifies the CSV against a pinned SHA-256 digest and caches the data locally. Later runs work offline. The `artifacts` directory contains the selected weights, training transformations and decision threshold. The example is a synthetic session. The returned score is uncalibrated.

## What was held out?

| Split | Available months | Sessions | Purchases | Rate |
| --- | --- | ---: | ---: | ---: |
| Training | February through September | 7,056 | 817 | 11.58% |
| Validation | October | 549 | 115 | 20.95% |
| Test | November and December | 4,725 | 976 | 20.66% |

The source contains no January or April rows. It provides month labels rather than full timestamps. The chronological split assumes the months belong to a single calendar cycle. Repeated summaries are retained because two visits can have identical features. There is no user identifier for an independent identity check.

### Inputs and training

- Fit the numerical transformations and category vocabulary on training rows alone. Apply log1p to page counts and durations, standardise continuous features, and one-hot encode categorical values. Unseen categories map to a zero block.
- Exclude PageValues because it depends on transaction-related information. Also exclude the aggregate exit and bounce rates. Month assigns the split. Revenue supplies only the target.
- Train with binary cross-entropy, L2 regularisation, mini-batch Adam and seed 42. Compare a linear model with 16- and 32-unit ReLU networks. Save the checkpoint with highest validation average precision, stopping after seven epochs without improvement.
- Select one model by validation average precision. Fix each candidate's threshold by maximising validation F1. Only then evaluate the test months. Test metrics are reported for every candidate so the validation choice can be audited.

## Results

| Candidate | Selected epoch | Validation AP | Test AP | Test precision | Test recall | Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 33 | .2554 | **.3460** | .2289 | .9898 | .3718 |
| **16-unit MLP** | 17 | **.3045** | .2970 | .2897 | .6691 | .4043 |
| 32-unit MLP | 16 | .3042 | .3040 | .2961 | .6650 | **.4097** |

Average precision (AP) summarises the precision–recall curve by weighting each precision value by the gain in recall. Identical scores are grouped. A constant score gives the test purchase rate of .2066. F1 instead evaluates a specific decision threshold.

The two networks were separated by less than .001 validation AP. The 16-unit network flagged 2,254 test sessions, including 653 true purchases and 1,601 false positives. Logistic regression identified 966 purchases but produced 3,255 false positives. Which trade-off is useful depends on the cost of a missed purchase versus a false alarm.

| Selected network | Purchase rate | AP | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| November | 25.35% | .3447 | .3439 | .6421 | .4479 |
| December | 12.51% | .2365 | .1976 | .7639 | .3140 |

December's purchase rate is roughly half November's. The drop in AP alone cannot distinguish a change in label prevalence from a change in ranking quality. This is one historical split with one seed. A follow-up could validate several rolling cutoffs and measure how the threshold transfers.

## Does the October winner change with the seed?

The difference in October AP between the two networks was only .0003 at seed 42. A follow-up repeated training at five seeds with the same examples, features and optimisation settings. Each run changes the initial weights and mini-batch order. The checkpoint rule stays fixed.

| Candidate | Mean October AP | Range | First place |
| --- | ---: | ---: | ---: |
| Logistic regression | .2550 | .2528–.2591 | 0/5 |
| 16-unit MLP | .3080 | .3040–.3203 | 2/5 |
| 32-unit MLP | .3140 | .3042–.3190 | 3/5 |

The 32-unit network led for seeds 7, 21 and 68. The 16-unit network led for 42 and 95. The choice between the networks is sensitive to the seed. All five runs share the same 549 validation sessions, so their variation only describes training randomness. The original seed-42 model and test report remain unchanged.

Run `python compare_seeds.py` to regenerate [all 15 validation results](reports/validation_seeds.csv). The [comparison](compare_seeds.py) uses training and October data only and leaves the exported model untouched.

## Inspect the run

- [Metrics, configuration and confusion counts](reports/metrics.json) and [per-epoch history](reports/history.csv)
- [Model and optimiser](model.py), [training pipeline](train.py), [prediction](predict.py) and [offline tests](test_model.py)
- Tests check analytic gradients against finite differences, tied scores, feature exclusions, temporal partitioning, model export and seed comparison without test rows.

## Data credit

C. Sakar and Y. Kastro, [Online Shoppers Purchasing Intention Dataset](https://doi.org/10.24432/C5F88Q), UCI Machine Learning Repository, 2018. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The published reports are derived from the transformations and split described above. Raw data and locally trained weights stay out of version control.
