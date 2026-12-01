# 290A-Project2
# SMS Spam Detection

## Question

Can a simple model flag spam text messages while rarely flagging real ones? Do the **words** of a message carry more signal than a handful of **hand-made features** (length, digits, capitals, links, money)? And how much of the apparent success comes from spam being templated, so that a test message has a near-copy in the training set?

## Data

**SMS Spam Collection** (UCI Machine Learning Repository, also on Kaggle as [`uciml/sms-spam-collection-dataset`](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)).

- 5,572 English text messages, each labeled by hand as `spam` or `ham` (a normal message). 5,169 are unique; the script keeps one copy of each text so a message cannot appear in both train and test.
- About 13% of the unique messages are spam (653 spam, 4,516 ham).
- Source paper: Almeida, Gómez Hidalgo and Yamakami (2011), *Contributions to the Study of SMS Spam Filtering: New Collection and Results*, ACM DocEng. Check the UCI page for the license before redistributing the file.
- Limits: the messages are from about 2011 and mostly UK and Singapore; today's scam texts (short links, delivery notices) are barely represented. Results here say little about modern spam.

The data is **not stored in this repo**. On the first run `main.py` downloads it (about 200 KB) with `kagglehub`. To work offline, put `spam.csv` in a `data/` folder or pass `--data path/to/spam.csv`. The file is not UTF-8, so it is read with `encoding="latin-1"`.

## How to run

```
conda env create -f environment.yml
conda activate spam-project
python main.py
```

Or without conda: `pip install -r requirements.txt` then `python main.py`.

- `python main.py --quick` uses tiny search grids, for a fast check that everything works.
- `python main.py --data path/to/spam.csv` uses a local copy of the data.

A full run takes a few minutes at most and needs no display. Everything is written to `outputs/`:

| File | Contents |
|---|---|
| `outputs/results.md` | All numbers: the model table, chosen settings, intervals, checks |
| `outputs/results.csv`, `nlp_variants.csv` | The same tables as CSV |
| `outputs/errors.txt` | Spam the best model missed and real messages it flagged |
| `outputs/figures/*.png` | Eight figures: EDA, loss curves, comparison, curves, importance, words, near-duplicates |

## Method

1. **Split:** 60% train, 20% validation, 20% test, stratified so each has the same share of spam. The random seed is fixed. All choices (settings, threshold, best model) use the validation set; the test set is scored once at the end.
2. **Baselines:** always predicting "ham" (about 87% accurate, catches nothing), and a logistic regression on message length alone.
3. **Features:** seven hand-made features (length, words, digits, capital share, `!` count, link flag, money flag); TF-IDF word features; and both combined.
4. **Models:** logistic regression, random forest, gradient boosting, Naive Bayes and a neural network. Each has a small search grid (including `class_weight="balanced"`), picked by **validation PR-AUC**.
5. **Neural network:** searched over layer size, L2 strength and learning rate, then trained one epoch at a time while logging training and validation loss (`nn_loss_curves.png`). The epoch with the lowest validation loss is kept.
6. **Threshold:** the lowest probability cutoff on the validation set that keeps precision at 0.95 or higher, which gives the most recall for a filter that rarely flags real messages.
7. **Uncertainty:** a 95% bootstrap interval on test precision, recall and F1 for the best model.
8. **Which features matter:** permutation importance for the hand-made features, and logistic regression weights for words.
9. **Near-duplicate check:** how many test spam messages have a close copy in the training set (cosine similarity of 0.8 or more), and whether recall differs for them.
10. **NLP variants:** stop-word removal and word pairs (bigrams), compared on the validation set.

**Why PR-AUC, precision and recall rather than accuracy or ROC-AUC:** only about 1 message in 8 is spam, so accuracy rewards guessing "ham", and ROC-AUC is near 0.99 for almost every model, which hides the differences.

## Results

<!-- Fill this in from outputs/results.md after running: -->

| Model | Precision | Recall | F1 |
|---|---|---|---|
| (best model on validation) | | | |
| (best hand-made model) | | | |
| Always "ham" | 0 (no spam flagged) | 0 | 0 |

Add: the best model with its 95% interval, the epoch where the network's validation loss was lowest, and the near-duplicate result.

## Interpretation and caveats

- The test set holds only about 130 spam messages, so one missed message changes recall by roughly 0.8 percentage points. Differences between the top models are often inside the bootstrap interval, so I do not rank them finely.
- Spam in this collection is templated ("call this number to claim your prize"). The near-duplicate check shows how much of the score depends on the test set having near-copies in training; real performance on new kinds of spam is likely lower.
- The threshold is a choice, not a fact: raising it flags fewer real messages and lets more spam through. `errors.txt` lists both kinds of mistake.
- The data is old and from a narrow set of senders, so nothing here shows the model works on today's messages.
