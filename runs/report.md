# Sweep report

- runs recorded: **40** (40 ok, 0 failed)
- wall clock: **198s**
- summed trial time: **192s**
- median trial: **3.3s**
- metric: `macro_f1` on the validation split

## Best configuration

| parameter | value |
| --- | --- |
| `clf__C` | `7.52653` |
| `clf__class_weight` | `balanced` |
| `clf__kind` | `logistic` |
| `features__kind` | `union` |
| `features__min_df` | `1` |
| `features__ngram_max` | `1` |
| `features__sublinear` | `False` |

Validation macro_f1 **0.6146**, accuracy 0.7380, fit 8.5s (run `run-b43844eff8aa`, budget 1.0).

## Top 12 runs

| rank | run | `clf__C` | `clf__class_weight` | `clf__kind` | `features__kind` | `features__min_df` | `features__ngram_max` | `features__sublinear` | macro_f1 | accuracy | fit s | budget |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `run-b43844eff8aa` | 7.52653 | balanced | logistic | union | 1 | 1 | False | 0.6146 | 0.7380 | 8.5 | 1 |
| 2 | `run-646ef1d631f8` | 5.27933 | balanced | logistic | union | 2 | 2 | False | 0.6127 | 0.7397 | 6.5 | 1 |
| 3 | `run-232c137c1fd9` | 0.2053 | balanced | linearsvc | char | 3 | 1 | True | 0.6099 | 0.7414 | 1.7 | 1 |
| 4 | `run-de10dc52dce6` | 12.3648 | none | logistic | char | 5 | 3 | True | 0.6062 | 0.7461 | 8.4 | 1 |
| 5 | `run-22fdfa976458` | 0.2665 | balanced | logistic | char | 1 | 3 | False | 0.6059 | 0.6965 | 8.5 | 1 |
| 6 | `run-03973a7ea4e1` | 0.111 | balanced | linearsvc | char | 2 | 3 | False | 0.6023 | 0.7427 | 2.8 | 1 |
| 7 | `run-cb592961f5e8` | 10.9379 | none | logistic | char | 2 | 2 | True | 0.6016 | 0.7498 | 7.8 | 1 |
| 8 | `run-c633af5bbdfc` | 1.10279 | balanced | logistic | word | 1 | 1 | False | 0.6012 | 0.7096 | 1.5 | 1 |
| 9 | `run-d749291a882d` | 1.96623 | balanced | linearsvc | char | 3 | 1 | True | 0.5985 | 0.7209 | 2.6 | 1 |
| 10 | `run-a8c9ce77686a` | 0.9138 | none | linearsvc | char | 5 | 3 | True | 0.5951 | 0.7471 | 3.3 | 1 |
| 11 | `run-189c08e552b0` | 11.0431 | balanced | linearsvc | char | 1 | 2 | True | 0.5949 | 0.7260 | 13.0 | 1 |
| 12 | `run-66fa70e510de` | 0.1311 | balanced | linearsvc | word | 5 | 2 | False | 0.5913 | 0.7183 | 0.5 | 1 |

## What each parameter did (full-budget runs)

**`clf__class_weight`**

| value | mean macro_f1 | runs |
| --- | --- | --- |
| `balanced` | 0.5855 | 24 |
| `none` | 0.5653 | 16 |

**`clf__kind`**

| value | mean macro_f1 | runs |
| --- | --- | --- |
| `logistic` | 0.5857 | 17 |
| `linearsvc` | 0.5713 | 23 |

**`features__kind`**

| value | mean macro_f1 | runs |
| --- | --- | --- |
| `char` | 0.5934 | 11 |
| `union` | 0.5792 | 13 |
| `word` | 0.5650 | 16 |

**`features__min_df`**

| value | mean macro_f1 | runs |
| --- | --- | --- |
| `2` | 0.5824 | 9 |
| `3` | 0.5794 | 9 |
| `5` | 0.5753 | 9 |
| `1` | 0.5742 | 13 |

**`features__ngram_max`**

| value | mean macro_f1 | runs |
| --- | --- | --- |
| `1` | 0.5859 | 9 |
| `2` | 0.5790 | 13 |
| `3` | 0.5721 | 18 |

**`features__sublinear`**

| value | mean macro_f1 | runs |
| --- | --- | --- |
| `True` | 0.5805 | 19 |
| `False` | 0.5747 | 21 |

## Split sensitivity

The winning configuration refit on 5 different stratified splits scores 0.6043 macro F1 on average (sd 0.0092, range 0.0242 across seeds [0, 1, 2, 3, 4]).

| split seed | macro F1 |
| --- | --- |
| 0 | 0.6146 |
| 1 | 0.6088 |
| 2 | 0.6066 |
| 3 | 0.6008 |
| 4 | 0.5905 |

## Reproducibility

Re-ran the top 10 configurations with 2 extra seed(s) each: **10/10** landed within 0.1 macro F1 of the original run.

| config | original | rerun mean | rerun sd | delta |
| --- | --- | --- | --- | --- |
| `run-b43844eff8aa` | 0.6146 | 0.6146 | 0.0000 | +0.0000 |
| `run-646ef1d631f8` | 0.6127 | 0.6127 | 0.0000 | +0.0000 |
| `run-232c137c1fd9` | 0.6099 | 0.6099 | 0.0000 | +0.0000 |
| `run-de10dc52dce6` | 0.6062 | 0.6062 | 0.0000 | +0.0000 |
| `run-22fdfa976458` | 0.6059 | 0.6059 | 0.0000 | +0.0000 |
| `run-03973a7ea4e1` | 0.6023 | 0.6023 | 0.0000 | +0.0000 |
| `run-cb592961f5e8` | 0.6016 | 0.6016 | 0.0000 | +0.0000 |
| `run-c633af5bbdfc` | 0.6012 | 0.6012 | 0.0000 | +0.0000 |
| `run-d749291a882d` | 0.5985 | 0.5985 | 0.0000 | +0.0000 |
| `run-a8c9ce77686a` | 0.5951 | 0.5951 | 0.0000 | +0.0000 |

