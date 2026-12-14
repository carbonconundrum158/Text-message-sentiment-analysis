# Emotion Detection in Short Text

CS 584 final project. We compare classical text representations and classifiers against a fine-tuned transformer for detecting **six emotions** (sadness, joy, love, anger, fear, surprise) in short Twitter messages. We also measure how much **conflicting labels** in the data hurt each approach.

**Team:** Derek Levine · Marta Fernandez · Sneha Shyam · Vinicius Moura Costa

---

## Research question

> Which combination of text representation and classifier best detects six emotions in short, informal text, and how much do conflicting labels cost each one?

## Dataset

We use the [Kaggle Emotions dataset](https://www.kaggle.com/datasets/nelgiriyewithana/emotions): **416,809** English Twitter messages, each labeled with one of six emotions. It follows the CARER setup (Saravia et al., 2018).

| Label | Emotion  | Share of data |
|:-----:|----------|--------------:|
| 0     | sadness  | 29.07% |
| 1     | joy      | 33.84% |
| 2     | love     | 8.3% |
| 3     | anger    | 13.8% |
| 4     | fear     | 11.4% |
| 5     | surprise | 3.59% |

Key findings from the data analysis:

- **Class imbalance.** Joy and sadness make up about 63% of the data. A model that always predicts joy reaches about 33.8% accuracy but a macro-F1 of only about 0.08, so **macro-F1 is our main metric**.
- **Length is a weak signal.** Mean length ranges from 18.5 words (sadness) to 20.8 (love), and the distributions overlap heavily.
- **Distinctive vocabulary.** Each emotion has clear χ² marker words (e.g. *worthless* for sadness, *terrified* for fear). Bigrams like "feel" + a descriptor are even more class-specific.
- **Conflicting labels.** 22,295 unique texts (44,650 rows, about 10.7% of the deduplicated data) appear with two different labels, mostly joy–love, fear–surprise and sadness–anger. This caps achievable accuracy at about 94.6%.

> The dataset is not included in this repo. Download it from Kaggle and place it at `[data/path/to/emotions.csv]`.

## Preprocessing

1. Removed URL/HTML artifacts from 4,655 texts (1.12%).
2. Dropped 1,526 exact duplicate text–label pairs, leaving **415,283** rows.
3. Built two dataset variants:
   - **Conflict-inclusive:** 415,283 rows
   - **Consistent-label:** 370,785 rows (all texts with conflicting labels removed)
4. Split 80/10/10 into train, validation and test, stratified by label and **split by unique text**, so no message appears in more than one split.

Stopwords are kept on purpose, since words like *not*, *so* and *very* carry emotional meaning.

## Models

Ten classical combinations plus one transformer, for **11 models** in total:

| Representation | Naive Bayes | Logistic Regression | Linear SVM |
|---|:---:|:---:|:---:|
| Bag of Words (uni / uni+bi) | ✔ | ✔ | ✔ |
| TF-IDF (raw / sublinear tf) | ✔ | ✔ | ✔ |
| Averaged Word2Vec (trained on train split) | — | ✔ | ✔ |
| Averaged GloVe (pretrained, Twitter) | — | ✔ | ✔ |

Naive Bayes needs non-negative features, so it is paired only with BoW and TF-IDF.

**DistilBERT** is fine-tuned end-to-end as an upper-bound reference.

## Evaluation

- **Main metric:** macro-F1. We also report accuracy and per-class precision, recall and F1.
- **Model selection:** hyperparameters are tuned on validation macro-F1, and the test set is used once at the end.
- **Label-noise experiment:** each model is trained on both variants and scored on the **same consistent-label test set**, which isolates the effect of noisy training labels.

<details>
<summary>Hyperparameter search space</summary>

| Component | Search space |
|---|---|
| BoW / TF-IDF | n-grams: uni or uni+bi · min df: 2, 5 · tf: raw or sublinear |
| Word2Vec | skip-gram · dim: 100, 300 · window: 3, 5 |
| GloVe (Twitter) | dim: 100, 200 |
| Naive Bayes | α: 0.01, 0.1, 0.5, 1.0 |
| Logistic Regression / Linear SVM | C: 0.01, 0.1, 1, 10 · class weight: none or balanced |
| DistilBERT | learning rate: 2, 3, 5 × 10⁻⁵ · 2–4 epochs with early stopping · max 64 tokens |

</details>

## Results

> **[To be filled in with final results.]**

| Model | Conflict-incl. test macro-F1 | Consistent test macro-F1 | Consistent test accuracy |
|---|---:|---:|---:|
| BoW + Naive Bayes | [ ] | [ ] | [ ] |
| BoW + Logistic Regression | [ ] | [ ] | [ ] |
| BoW + Linear SVM | [ ] | [ ] | [ ] |
| TF-IDF + Naive Bayes | [ ] | [ ] | [ ] |
| TF-IDF + Logistic Regression | [ ] | [ ] | [ ] |
| TF-IDF + Linear SVM | [ ] | [ ] | [ ] |
| Word2Vec + Logistic Regression | [ ] | [ ] | [ ] |
| Word2Vec + Linear SVM | [ ] | [ ] | [ ] |
| GloVe + Logistic Regression | [ ] | [ ] | [ ] |
| GloVe + Linear SVM | [ ] | [ ] | [ ] |
| DistilBERT (fine-tuned) | [ ] | [ ] | [ ] |

**Key findings:** [best model, effect of conflicting labels, DistilBERT gain vs cost]

## Repository structure

> [Update to match the actual layout.]

```
.
├── data/              # dataset goes here (not tracked)
├── notebooks/         # exploratory data analysis
├── src/               # preprocessing, features, models, evaluation
├── results/           # metrics, figures
├── requirements.txt
└── README.md
```

## Getting started

Built with Python, using pandas, scikit-learn, gensim, and Hugging Face Transformers on PyTorch (a GPU is recommended for DistilBERT).

```bash
git clone https://github.com/carbonconundrum158/Text-message-sentiment-analysis.git
cd Text-message-sentiment-analysis
pip install -r requirements.txt
```

Then run:

```bash
# [Replace with your actual commands]
python [preprocess script]       # clean data and build both variants + splits
python [train classical script]  # BoW / TF-IDF / Word2Vec / GloVe models
python [train distilbert script] # fine-tune DistilBERT
python [evaluate script]         # metrics and figures
```

Random seeds are fixed for reproducibility.

## Team

| Member | Contributions |
|---|---|
| Derek Levine | [role] |
| Marta Fernandez | [role] |
| Sneha Shyam | [role] |
| Vinicius Moura Costa | [role] |

## References

1. E. Saravia, H.-C. T. Liu, Y.-H. Huang, J. Wu, and Y.-S. Chen. "CARER: Contextualized Affect Representations for Emotion Recognition." *EMNLP*, 2018.
2. T. Mikolov, K. Chen, G. Corrado, and J. Dean. "Efficient Estimation of Word Representations in Vector Space." *arXiv:1301.3781*, 2013.
3. J. Pennington, R. Socher, and C. D. Manning. "GloVe: Global Vectors for Word Representation." *EMNLP*, 2014.
4. V. Sanh, L. Debut, J. Chaumond, and T. Wolf. "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter." *arXiv:1910.01108*, 2019.
5. F. Pedregosa et al. "Scikit-learn: Machine Learning in Python." *JMLR*, 12, 2011.
