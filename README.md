# Sentiment analysis for Nigerian languages
**Hausa · Igbo · Nigerian Pidgin · Yorùbá**

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ibrahim219/naija-sentiment/blob/main/naija_sentiment.ipynb)

Can a computer tell whether a tweet in a Nigerian language is positive, neutral or negative? This project compares a simple character-level baseline with a transformer pre-trained on African languages, on the AfriSenti benchmark (SemEval-2023 Task 12). It also tests whether **one model trained on all four languages** beats separate per-language models.

<!-- RESULTS: after running the notebook, replace this comment with your table, e.g.

| Macro-F1 (test) | Baseline | AfroXLMR (one language) | AfroXLMR (all four) |
|---|---|---|---|
| Hausa | 0.xx | 0.xx | 0.xx |
| Igbo | 0.xx | 0.xx | 0.xx |
| Nigerian Pidgin | 0.xx | 0.xx | 0.xx |
| Yorùbá | 0.xx | 0.xx | 0.xx |

![Results](results/macro_f1.png)
![Confusion matrices](results/confusion_matrices.png)
-->

## Why this matters

Each of these languages has tens of millions of speakers, yet most sentiment tools are built for English. Nigerian tweets also mix languages constantly (Pidgin + English, Hausa + English), use non-standard spelling and often drop tone marks. That breaks tools trained on clean text.

## Method

| Step | Detail |
|---|---|
| Data | [AfriSenti](https://arxiv.org/abs/2302.08956): tweets labelled positive / neutral / negative by native speakers. Loaded from the Parquet copy [`mteb/AfriSentiClassification`](https://huggingface.co/datasets/mteb/AfriSentiClassification) (train / validation / 2,048-tweet test sample per language). |
| Baseline | TF-IDF over character 1–5-grams + logistic regression (class-balanced). `C` is tuned on the validation set. |
| Transformer | [AfroXLMR-base](https://huggingface.co/Davlan/afro-xlmr-base) (XLM-R-base adapted to 17 African languages), fine-tuned for 3 epochs, lr 2e-5, max 128 tokens. Best epoch chosen by validation macro-F1. |
| Joint model | The same transformer trained once on all four training sets combined, then tested per language. |
| Metric | Macro-F1 on the test set (the official SemEval metric), plus accuracy. |
| Error analysis | Confusion matrices and a hand-read sample of misclassified tweets per language. |

Seeds are fixed (42). The test sets are a fixed sample, so the scores are not directly comparable with the official SemEval leaderboard.

## Run it

Click **Open in Colab** above, set **Runtime → Change runtime type → T4 GPU**, then **Run all**. It takes about 1 hour on the free GPU. One manual step: the notebook asks you to read sample tweets and confirm which label number means positive, neutral and negative.

## What I found

<!-- Fill in from the notebook's "Your analysis" section, e.g.:
- The transformer beat the baseline most on ___, and least on ___.
- Neutral was the hardest class: it was most often confused with ___.
- Training on all four languages helped ___ (the language with the least data) by ___ F1.
- Many errors were code-switched tweets such as ___, or sarcasm such as ___.
-->

## References

- S. H. Muhammad et al. *AfriSenti: A Twitter Sentiment Analysis Benchmark for African Languages.* EMNLP 2023.
- S. H. Muhammad et al. *SemEval-2023 Task 12: Sentiment Analysis for African Languages (AfriSenti-SemEval).* 2023.
- J. O. Alabi et al. *Adapting Pre-trained Language Models to African Languages via Multilingual Adaptive Fine-Tuning.* COLING 2022.

## License

Code: MIT. The AfriSenti data and the AfroXLMR model keep their own licences; see their pages.
