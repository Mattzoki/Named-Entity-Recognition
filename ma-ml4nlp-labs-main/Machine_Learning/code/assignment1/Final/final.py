import csv
import argparse
import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
import json
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)
import os
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
import re
import gensim

gazette = {}
selected_features = ['is_capitalized', 'is_Per', 'is_Org', 'is_Loc', 'pos']


def load_gazette(filepath='gazette.json'):
    """
    Loads a gazetteer from a JSON file.

    Parameters
    ----------
    filepath : str, optional
        Path to the JSON file containing the gazetteer data. Default is 'gazette.json'.

    Returns
    -------
    None
    """
    global gazette
    print('\n'+'Extracting Gazette Information from json')
    with open(filepath, 'r', encoding='utf-8') as f:
        gazette = json.load(f)


def extract_features(inputfile, preset_variables=False):
    """
    Extracts features from a CONLL file and returns a list of feature dictionaries.

    If a preprocessed CSV file exists and `preset_variables` is True, it loads the features from the CSV file.
    Otherwise, it processes the input CONLL file to extract features and saves them to a CSV file.

    Args:
        inputfile (str): Path to the input CONLL file.
        preset_variables (bool, optional): Whether to use an existing CSV file if available. Defaults to False.

    Returns:
        list: A list of dictionaries, each containing features for a token in the input file.
    """

    print('\n'+f"Extracting features for {inputfile}")
    file_name = os.path.basename(inputfile).replace('.conll', '')
    print(preset_variables, os.path.exists(f'{file_name}.csv'))
    if os.path.exists(f'{file_name}.csv') and preset_variables:
        print('\n'+'Using Existing File')
        df_from_csv = pd.read_csv(f'{file_name}.csv', keep_default_na=False)
        features = df_from_csv.to_dict(orient='records')
        return features
    else:
        data = []
        total = 0
        with open(inputfile, "r", encoding="utf8") as infile:
            lines = infile.readlines()
            total = len(lines)

        x = 1
        sentences = []
        sentence = []
        for line in lines:
            line = line.strip()
            if line:
                sentence.append(line.split())
            else:
                if sentence:
                    sentences.append(sentence)
                    sentence = []
        if sentence:
            sentences.append(sentence)

        for sentence in sentences:
            tokens = [tok[0] for tok in sentence]
            pos_tags = [tok[1] for tok in sentence]
            chunk_tags = [tok[2] for tok in sentence]
            for i, token in enumerate(tokens):
                prev_word = tokens[i - 1] if i > 0 else "<START>"
                next_word = tokens[i + 1] if i < len(tokens) - 1 else "<END>"
                chunk_label = chunk_tags[i]
                pos = pos_tags[i]
                escaped_token = re.escape(token)
                print(
                    f"\rProcessing iteration {x}/{total}", end="", flush=True)
                pattern = re.compile(fr"^{escaped_token} | {escaped_token}$")

                feature_dict = {
                    "token": token,
                    'chunk_tag': chunk_label,
                    "is_capitalized": int(token[0].isupper()) or int(token.isupper()) or int(any(char.isupper() for char in token)),
                    "pos": pos,
                    "prev_word": prev_word,
                    "next_word": next_word,
                    "is_Per": len(next((s for s in gazette['Person'] if pattern.search(s)), [])) > 0,
                    "is_Org": len(next((s for s in gazette['Organisation'] if pattern.search(s)), [])) > 0,
                    "is_Loc": len(next((s for s in gazette['Location'] if pattern.search(s)), [])) > 0,
                }
                x = x+1
                data.append(feature_dict)

        feature_df = pd.DataFrame(data)
        feature_df.to_csv(f'{file_name}.csv', index=False)
        return data


def extract_targets(file):
    """
    Extracts NER labels (targets) from a CoNLL-format file.

    Parameters
    ----------
    trainingfile : str
        Path to the CoNLL-format file containing NER labels.

    Returns
    -------
    targets : list of str
        List of NER labels corresponding to each token.
    """
    print('\n'+f"Extracting labels for {file}")
    with open(file, "r", encoding="utf8") as infile:
        return [line.split()[-1] for line in infile if line.strip()]


def create_classifier(
    conllfile,
    modelname="logreg",
    use_embeddings=False,
    word_embedding_model=None,
    preset_variables=False
):
    """
    Creates and trains a machine learning classifier (Logistic Regression, SVC, or Naive Bayes) on token-based
    features, optionally using word embeddings for feature representation.

    The function reads a CoNLL-format file, extracts selected features and/or word embeddings for each token,
    and trains the specified classifier model.

    Args:
        conllfile (str): Path to the CoNLL-format file containing tokenized text and associated NER labels.
        modelname (str, optional): The classifier model to use ('logreg', 'SVC', or 'NB'). Default is 'logreg'.
        use_embeddings (bool, optional): Whether to use word embeddings in the feature representation. Default is False.
        word_embedding_model (dict, optional): A pre-trained word embedding model (e.g., Word2Vec) used when `use_embeddings=True`.

    Returns:
        tuple: A tuple containing:
            - model: The trained classifier model (LogisticRegression, LinearSVC, or ComplementNB).
            - vec: The fitted DictVectorizer used to transform the features into a sparse matrix.

    Raises:
        ValueError: If `use_embeddings` is True but `word_embedding_model` is not provided.
        ValueError: If an unsupported model name is provided.

    Example:
        >>> model, vec = create_classifier("train_file.conll", modelname="SVC", use_embeddings=True, word_embedding_model=word2vec_model)
    """

    print('\n'+f"Creating Classifier using {conllfile} for model {modelname}")
    modelname = modelname.lower()
    labels = []
    dense_vectors = []
    traditional_features = []
    fixed_class_weights = {
        "B-LOC": 1.0,
        "B-MISC": 1.0,
        "B-ORG": 1.0,
        "B-PER": 1.0,
        "I-LOC": 1.0,
        "I-MISC": 1.0,
        "I-ORG": 1.0,
        "I-PER": 1.0,
        "O": 0.1,
    }
    if use_embeddings and word_embedding_model is None:
        raise ValueError(
            "A word embedding model must be provided when `use_embeddings=True`.")

    conllinput = open(conllfile, 'r')
    csvreader = csv.reader(conllinput, delimiter='\t', quotechar='|')
    if use_embeddings:
        for row in csvreader:
            if len(row) > 0:
                token_vector = word_embedding_model[row[0]] if row[0] in word_embedding_model else [
                    0] * 300
                pt_vector = word_embedding_model[row[3]] if row[3] in word_embedding_model else [
                    0] * 300
                nt_vector = word_embedding_model[row[4]] if row[4] in word_embedding_model else [
                    0] * 300
                dense_vectors.append(np.concatenate(
                    (token_vector, pt_vector, nt_vector)))
    print('1')
    main_features = extract_features(
        conllfile, preset_variables=preset_variables)
    if use_embeddings:
        traditional_features = [
            {
                feature: feature_dict[feature]
                for feature in selected_features
                if feature in feature_dict
            }
            for feature_dict in main_features
        ]
    else:
        traditional_features = main_features
    labels = extract_targets(conllfile)

    vec = DictVectorizer()
    sparse_features = vec.fit_transform(traditional_features)

    combined_vectors = []
    if use_embeddings:
        sparse_vectors = np.array(sparse_features.toarray())
        for index, vector in enumerate(sparse_vectors):
            combined_vector = np.concatenate((vector, dense_vectors[index]))
            combined_vectors.append(combined_vector)
    else:
        combined_vectors = sparse_features

    if modelname == "logreg":
        model = LogisticRegression(max_iter=1000, solver='lbfgs')
    elif modelname == "svc":
        model = LinearSVC(
            max_iter=10000,
            dual=False,
            tol=0.001,
            class_weight=fixed_class_weights,
            loss="squared_hinge",
            intercept_scaling=0.1,
        )
    elif modelname == "nb":
        model = ComplementNB(alpha=0.5, fit_prior=False)
    else:
        raise ValueError(
            f"Unsupported model name: {modelname}, please choose between Logreg, SVC and NB, case insensitive")

    print('\n'+'Starting to Train')
    print(combined_vectors.shape, combined_vectors[0].shape)
    model.fit(combined_vectors, labels)
    return model, vec


def classify_data(model, vec, inputdata, outputfile, use_embeddings=False, word_embedding_model=None, preset_variables=False):
    """
    Creates and trains a machine learning classifier using token-based features and optional word embeddings.

    The function processes a CoNLL-format file, extracts features (with or without word embeddings),
    and trains a classifier model (Logistic Regression, SVC, or Naive Bayes).

    Args:
        conllfile (str): Path to the CoNLL-format file containing tokenized text and NER labels.
        modelname (str, optional): Classifier model to use ('logreg', 'SVC', or 'NB'). Default is 'logreg'.
        use_embeddings (bool, optional): Whether to use word embeddings in feature representation. Default is False.
        word_embedding_model (dict, optional): Pre-trained word embedding model (e.g., Word2Vec) used when `use_embeddings=True`.
        preset_variables (bool, optional): Whether to use preset feature extraction. Default is False.

    Returns:
        tuple: A tuple containing:
            - model: The trained classifier model (LogisticRegression, LinearSVC, or ComplementNB).
            - vec: The fitted DictVectorizer for transforming features into a sparse matrix.

    Raises:
        ValueError: If `use_embeddings` is True but `word_embedding_model` is not provided.
        ValueError: If an unsupported model name is specified.

    """

    print('\n'+f"Classifying Data for {inputdata}")
    if use_embeddings and word_embedding_model is None:
        raise ValueError(
            "A word embedding model must be provided when `use_embeddings=True`.")

    dense_vectors = []
    traditional_features = []

    conllinput = open(inputdata, 'r')
    csvreader = csv.reader(conllinput, delimiter='\t', quotechar='|')
    if use_embeddings:
        for row in csvreader:
            if len(row) > 0:
                token_vector = word_embedding_model[row[0]] if row[0] in word_embedding_model else [
                    0] * 300
                pt_vector = word_embedding_model[row[3]] if row[3] in word_embedding_model else [
                    0] * 300
                nt_vector = word_embedding_model[row[4]] if row[4] in word_embedding_model else [
                    0] * 300
                dense_vectors.append(np.concatenate(
                    (token_vector, pt_vector, nt_vector)))

    print('2')
    main_features = extract_features(inputdata, preset_variables)
    if use_embeddings:
        traditional_features = [
            {
                feature: feature_dict[feature]
                for feature in selected_features
                if feature in feature_dict
            }
            for feature_dict in main_features
        ]
    else:
        traditional_features = main_features

    sparse_features = vec.transform(traditional_features)
    combined_vectors = []

    if use_embeddings:
        sparse_vectors = np.array(sparse_features.toarray())
        for index, vector in enumerate(sparse_vectors):
            combined_vector = np.concatenate((vector, dense_vectors[index]))
            combined_vectors.append(combined_vector)
    else:
        combined_vectors = sparse_features

    predictions = model.predict(combined_vectors)

    with open(outputfile, "w") as outfile:
        counter = 0
        for line in open(inputdata, "r"):
            if len(line.rstrip("\n").split()) > 0:
                outfile.write(line.rstrip("\n") + "\t" +
                              predictions[counter] + "\n")
                counter += 1


def convert_conll_file_format(input_file, output_file, preset_variables=False):
    """
    Converts a CoNLL file into a new format with additional features and labels.

    This function extracts features and labels from the input CoNLL file, then writes them
    into a new CoNLL file in a modified format, including additional feature columns for 
    capitalization, part-of-speech, chunk tags, neighboring words, and entity types.

    Args:
        input_file (str): Path to the input CoNLL file.
        output_file (str): Path to the output CoNLL file.

    Raises:
        ValueError: If the lengths of extracted features and targets do not match.
    """

    print('\n' +
          f"Converting ConLL file from {input_file} to {output_file} using new format")
    print('3')
    features = extract_features(input_file, preset_variables)
    targets = extract_targets(input_file)

    if len(features) != len(targets):
        raise ValueError(
            "The length of `features` and `targets` must be the same.")

    with open(output_file, "w", encoding="utf-8") as file:
        for row, label in zip(features, targets):
            token = row.get("token", "")
            is_capitalized = row.get("is_capitalized", 0)
            pos = row.get("pos", "")
            chunk_tag = row.get("chunk_tag", "")
            prev_word = row.get("prev_word", "<START>")
            next_word = row.get("next_word", "<END>")
            is_per = row.get("is_Per", 0)
            is_org = row.get("is_Org", 0)
            is_loc = row.get("is_Loc", 0)

            file.write(
                f"{token}\t{is_capitalized}\t{pos}\t{chunk_tag}\t{prev_word}\t{next_word}\t"
                f"{is_per}\t{is_org}\t{is_loc}\t{label}\n"
            )

            if next_word == "<END>":
                file.write("\n")


def evaluate_file(pred, gold):
    """
    Evaluates the performance of a predicted file against a gold standard file.

    This function compares the predicted and gold standard targets using classification metrics 
    such as precision, recall, and F1-score. It also prints a confusion matrix, adjusting the 
    'O' label for better readability.

    Args:
        pred (str): Path to the predicted CoNLL file.
        gold (str): Path to the gold standard CoNLL file.

    Prints:
        - Classification report showing precision, recall, and F1-score for each label.
        - Confusion matrix showing the performance of the classification.
    """

    print('\n'+f"Evaluating file {gold}")
    pred_targets = extract_targets(pred)
    gold_targets = extract_targets(gold)

    labels = [
        "B-LOC",
        "B-MISC",
        "B-ORG",
        "B-PER",
        "I-LOC",
        "I-MISC",
        "I-ORG",
        "I-PER",
        "O",
    ]

    specific_labels = [x for x in labels if x in gold_targets]

    print('\n' +
          classification_report(
              gold_targets,
              pred_targets,
              target_names=specific_labels,
              zero_division=0,
          )
          )

    cf_matrix = confusion_matrix(gold_targets, pred_targets)

    if 'O' in specific_labels:
        o_index = specific_labels.index("O")
        cf_matrix[o_index, o_index] /= 100

    print('\n'+"Confusion Matrix:")
    print(cf_matrix)


def str2bool(value):
    """
    Converts a string representation of a boolean value to an actual boolean.

    This function converts common string representations of boolean values (e.g., 'true', 'false', '1', '0')
    into corresponding Python boolean values (True or False). It raises an error if the input value is not
    recognized as a valid boolean.
    """

    if isinstance(value, bool):
        return value
    if value.lower() in {'true', 't', 'yes', '1'}:
        return True
    elif value.lower() in {'false', 'f', 'no', '0'}:
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def main(argv=None):
    """
    Trains a machine learning model for text classification and applies it to classify input data.

    This function handles parsing command-line arguments, loading training and testing data, 
    training a classifier, and applying it to classify the test data. Results are saved to an output file.

    Args:
        argv (list, optional): List of command-line arguments. Defaults to `sys.argv`.

    Command-line Arguments:
        - `--trainingfile` or `-tr`: Path to the training file (required unless `--presetVariables` is provided).
        - `--testingfile` or `-te`: Path to the input file to classify (required).
        - `--model` or `-m`: Classifier model to use (default is logistic regression).
        - `--presetVariables` or `-p`: Use preset variables instead of a training file.
        - `--useEmbeddings` or `-e`: Whether to use word embeddings (default is False).
        - `--languageModel` or `-l`: Path to the language model for embeddings (required if `--useEmbeddings` is True).

    """

    print('\n'+"Initialising System and extracting arguments")
    parser = argparse.ArgumentParser(
        description="Train and apply a machine learning model for text classification.")

    parser.add_argument(
        "--trainingfile", "-tr",
        type=str,
        help="Path to the training file (required if --presetVariables is not provided)."
    )

    parser.add_argument(
        "--testingfile", "-te",
        type=str,
        required=True,
        help="Path to the input file to classify (required)."
    )

    parser.add_argument(
        "--model", "-m",
        type=str,
        help="Model to be used to classify data. Defaults to logistic regression"
    )

    parser.add_argument(
        "--presetVariables", "-p",
        type=str2bool,
        help="Preset Data to use instead of a training file. Overrides the need for --trainingfile."
    )

    parser.add_argument(
        "--useEmbeddings", "-e",
        type=str2bool,
        help="Whether or not to use word embeddings during model training. Default is set as False."
    )

    parser.add_argument(
        "--languageModel", "-l",
        type=str,
        help="Language Model used for training the word embeddings. Required if --useEmbeddings is True"
    )

    args = parser.parse_args(argv)

    if not args.presetVariables and not args.trainingfile:
        parser.error(
            "Either --trainingfile or --presetVariables must be provided.")

    if args.useEmbeddings and not args.languageModel:
        parser.error(
            "If -useEmbeddings is True, a language model has to be provided in --languageModel")

    trainingfile = args.trainingfile
    testingfile = args.testingfile
    preset_variables = args.presetVariables
    useEmbeddings = args.useEmbeddings
    languageModel = args.languageModel
    model = args.model
    outputfile = './Predictions.conll'

    if languageModel and useEmbeddings:
        print('\n' + 'Loading up language model')
        languageModel = gensim.models.KeyedVectors.load_word2vec_format(
            languageModel, binary=True)

    print('\n'+"Extracted Arguments:")
    print('\n'+f"{'Training File:':<20} {trainingfile}")
    print('\n'+f"{'Input File:':<20} {testingfile}")
    print('\n'+f"{'Preset Variables:':<20} {preset_variables}")
    print('\n'+f"{'Use Embeddings:':<20} {useEmbeddings}")
    print('\n'+f"{'Language Model:':<20} {languageModel}")
    print('\n'+f"{'Model:':<20} {model}")

    load_gazette()
    newTrain = os.path.basename(trainingfile)
    newTest = os.path.basename(testingfile)
    convert_conll_file_format(trainingfile, newTrain,
                              preset_variables=preset_variables)
    convert_conll_file_format(testingfile, newTest,
                              preset_variables=preset_variables)
    model, vec = create_classifier(
        newTrain,
        modelname=model,
        use_embeddings=useEmbeddings,
        word_embedding_model=languageModel,
        preset_variables=preset_variables
    )
    classify_data(model, vec, newTest, outputfile,
                  use_embeddings=useEmbeddings, word_embedding_model=languageModel, preset_variables=preset_variables)
    evaluate_file(outputfile, newTest)


if __name__ == "__main__":
    main()
