Overview:
This script trains a machine learning model for text classification, specifically for named entity recognition (NER). It supports using word embeddings and different classifier models (Logistic Regression, SVC, or Naive Bayes). It can handle CoNLL format files for tokenized text and apply classification on a test file.

run pip install -r requirements.txt

Command-Line Arguments:
You can run the script from the terminal using the following arguments:

1. `--trainingfile` or `-tr`:
   - Description: Path to the training file in CoNLL format.
   - Required: Yes (unless `--presetVariables` is provided).

2. `--testingfile` or `-te`:
   - Description: Path to the file to classify.
   - Required: Yes.

3. `--model` or `-m`:
   - Description: Classifier model to use. Options: `logreg`, `SVC`, `NB`. Default is `logreg`.
   - Required: No (defaults to Logistic Regression).

4. `--presetVariables` or `-p`:
   - Description: If set to `True`, use preset variables instead of a training file.here we use existing files for the test train and dev data for extracting gazetter information which otherwise takes a long time
   - Required: No.

5. `--useEmbeddings` or `-e`:
   - Description: Whether to use word embeddings for training. Options: `True` or `False`. Default is `False`.
   - Required: No.

6. `--languageModel` or `-l`:
   - Description: Path to the language model to use when `--useEmbeddings` is `True`.
   - Required: Yes (if `--useEmbeddings` is `True`).

Example Usage:

Using Logistic Regression without Embeddings:
   
   python script_name.py --trainingfile train_file.conll --testingfile test_file.conll
