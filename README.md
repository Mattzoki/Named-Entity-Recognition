# Named Entity Recognition with Machine Learning

My work for the *Machine Learning for NLP* course (MA Text Mining, Vrije Universiteit Amsterdam). The goal was to build classical machine learning NER systems on **CoNLL-2003** and to find out which features and models work best. The write-up is in [Main-Papers](https://github.com/Mattzoki/Main-Papers).

## What I did

- **Assignment 1:** built a baseline NER system (logistic regression on the token itself) and evaluated it with classification reports and confusion matrices.
- **Assignment 2:** extended it with richer features (POS tag, chunk tag, capitalisation, previous and next word, gazetteer lookups for person, organisation and location) and word-embedding features, and compared sparse and dense representations.
- **Feature ablation:** ran 130 feature combinations and scored them by macro F1, because the "O" class dominates the data. Macro F1 ranged from about 0.37 to 0.87. The best combination used token, chunk tag, capitalisation, POS, previous and next word, and a person gazetteer flag (about 0.868). POS tags added little, while token-context features mattered more.

## Layout

| Path | Contents |
| --- | --- |
| `ma-ml4nlp-labs-main/Machine_Learning/code/assignment1/` | Baseline notebook (`basic_system.ipynb`), preprocessing, gazetteer (`gazette.json`) and ablation results (`results.json`) |
| `ma-ml4nlp-labs-main/Machine_Learning/code/assignment2/` | `ner_machine_learning.py`: feature extraction, classifier training and prediction |
| `ma-ml4nlp-labs-main/Machine_Learning/code/assignment3/` | Feature ablation and other systems |
| `ml4nlp_24_latex/` | ACL-style LaTeX template used for the report |
| Reference PDFs | CoNLL-2003 shared task paper, NER feature overview, coreference paper |

## Running

```bash
pip install scikit-learn pandas gensim nltk matplotlib tqdm jupyter
```

Then open `basic_system.ipynb` in `code/assignment1/`. The notebooks read CoNLL-formatted files from `data/conll2003/`. Word-embedding features need a pretrained word2vec model, which is too large to include here.

## Stack

Python, scikit-learn (logistic regression, `DictVectorizer`), gensim word embeddings, NLTK, pandas, matplotlib.
