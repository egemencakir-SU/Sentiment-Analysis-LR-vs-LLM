import sys
import subprocess
import importlib.util

REQ_PACKAGES = {
    "joblib": "joblib",
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "torch": "torch",
    "transformers": "transformers",
    "sentencepiece": "sentencepiece",
    "accelerate": "accelerate",
}

def ensurePackages():
    missing = []
    for module_name, pip_name in REQ_PACKAGES.items():
        if importlib.util.find_spec(module_name) is None:
            missing.append(pip_name)

    if missing:
        print("Installing the missing packages:", ", ".join(missing))

        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])

        print("Package installation is done")

ensurePackages()

"""
## Step 1: Setup

- Imports the libraries needed for both the LR and LLM parts.
- Sets up the student id, dataset id, and seed.
- Defines the required local data/model/output paths.
- Checks whether the dataset files exist in the expected folder structure.
"""
import os
import re
import gc
import json
import math
import time
import random
import joblib
import warnings
import torch
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.linear_model import LogisticRegression
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
warnings.filterwarnings("ignore")
###################################################################
studentID = 2500759
datasetID = 52
SEED = studentID

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True    ## Makes CUDA behavior more reproducible
torch.backends.cudnn.benchmark = False        # Disable automatic kernel search for more stable reproducibility

print("the student id number is:", studentID)
print("dataset id number is (It should be 52):", datasetID)
print("device:", "cuda" if torch.cuda.is_available() else "cpu") 
###################################################################
''' for google colab
GOOGLE_DRIVE_PATH_AFTER_MYDRIVE = 'CE807-Project'
GOOGLE_DRIVE_PATH = os.path.join('/content/gdrive/MyDrive', GOOGLE_DRIVE_PATH_AFTER_MYDRIVE)

DATA_PATH = os.path.join(GOOGLE_DRIVE_PATH, 'data', str(DATASET_ID))
MODEL_PATH = os.path.join(GOOGLE_DRIVE_PATH, 'model', str(student_id))
OUTPUT_PATH = GOOGLE_DRIVE_PATH

LR_MODEL_DIR = os.path.join(MODEL_PATH, 'model_dis')
LLM_MODEL_DIR = os.path.join(MODEL_PATH, 'model_unsup')
'''
###################################################################
BASE_DIR = '.'  # Use the current working directory as the project root

DATA_PATH = os.path.join(BASE_DIR, 'data', str(datasetID))    # data path: ./data/datasetID/
MODEL_PATH = os.path.join(BASE_DIR, 'model', str(studentID))  # model path: ./model/studentID/
OUTPUT_PATH = BASE_DIR                                        # final output files in the current project folder

LR_MODEL_DIR = os.path.join(MODEL_PATH, 'model_dis')     # Folder for Logistic Regression artifacts
LLM_MODEL_DIR = os.path.join(MODEL_PATH, 'model_unsup')  # Folder for LLM metadata and related files

os.makedirs(MODEL_PATH, exist_ok=True)
os.makedirs(OUTPUT_PATH, exist_ok=True)
os.makedirs(LR_MODEL_DIR, exist_ok=True)
os.makedirs(LLM_MODEL_DIR, exist_ok=True)

tr_file = os.path.join(DATA_PATH, 'train.csv')
val_file = os.path.join(DATA_PATH, 'valid.csv')
tst_file = os.path.join(DATA_PATH, 'test.csv')

print('DATA_PATH =', DATA_PATH)
print('MODEL_PATH =', MODEL_PATH)
print('OUTPUT_PATH =', OUTPUT_PATH)
print('LR_MODEL_DIR =', LR_MODEL_DIR)
print('LLM_MODEL_DIR =', LLM_MODEL_DIR)
print('train file exists:', os.path.exists(tr_file))
print('validation file exists:', os.path.exists(val_file))
print('test file exists :', os.path.exists(tst_file))

if not os.path.exists(tr_file):
    raise FileNotFoundError(f"train.csv is missing")
    print("train.csv is missing")
if not os.path.exists(val_file):
    raise FileNotFoundError(f"valid.csv is missing")
    print("valid.csv is missing")
if not os.path.exists(tst_file):
    raise FileNotFoundError(f"test.csv is missing")
    print("test.csv is missing")
###################################################################
"""## Step 2: Helper Functions

- R_DATA: Reads CSV file and prints summary
- NORM_LBL: Standardizes sentiment labels
- CLEAN_BASIC: Applies very light cleaning to text
- CLEAN_STRONG: Applies strong cleaning to text
- SUPERVISED_DF: Creates the cleaned text columns.
- NORM_LBL: Prints the class counts
- CALC_MACRO_F1: Calculates macro F1
- saveJSON: Saves the objects to JSON
- loadJSON: Loads the JSON back into Python
"""
###################################################################
def R_DATA(filename):  #Reads the csv file and prints a small summary

    df = pd.read_csv(filename)

    print(f"{filename} -> rows={len(df)}, cols={list(df.columns)}")

    return df

###################################################################
def CLEAN_BASIC(text):  #Light text cleaning

    text = str(text)
    text = text.replace('â€™', "'")
    text = text.replace('â€\x9d', '"').replace('â€œ', '"')
    text = text.replace('ðŸ¤£', ' ')

    text = re.sub(r'\[\[VIDEOID:[^\]]+\]\]', ' ', text)
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    #print(text)

    return text
###################################################################
def CLEAN_STRONG(text): #strong text cleaning

    text = CLEAN_BASIC(text).lower()

    text = re.sub(r"[^a-z0-9\s'!?.,-]", ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    #print(text)

    return text
###################################################################
def SUPERVISED_DF(df): #creates the cleaned version of the text columns.

    out = df.copy()
    out['text_raw'] = out['text'].astype(str)
    out['text_clean_basic'] = out['text_raw'].apply(CLEAN_BASIC)
    out['text_clean_strong'] = out['text_raw'].apply(CLEAN_STRONG)

    if 'sentiment' in out.columns:
        out['sentiment'] = out['sentiment'].apply(NORM_LBL)

    #print(out)
    return out
###################################################################
def NORM_LBL(asd):  #standardizes sentiment labels into consistent values like positive/negative. Its not necessary if the data is consistent and could be removed

    if pd.isna(asd):
        return asd

    asd = str(asd).strip().lower()

    if asd in ['positive', 'pos', '1', 'true']:
        return 'positive'

    if asd in ['negative', 'neg', '0', 'false']:
        return 'negative'

    #print(asd)
    return asd
###################################################################
def PRINT_LBL_DIST(df, name):  #prints the class counds and percentages

    if 'sentiment' not in df.columns:
        print(f'{name}: no sentiment column')

        return

    distribution = df['sentiment'].value_counts(dropna=False)
    ratio = (df['sentiment'].value_counts(normalize=True, dropna=False) * 100).round(2)

    print(f'\n{name} label distribution')
    print(pd.concat([distribution.rename('count'), ratio.rename('percent')], axis=1))
###################################################################
def CALC_MACRO_F1(y_true, y_pred): #computes macro F1 value

    return f1_score(y_true, y_pred, average='macro')
###################################################################
def saveJSON(obj, path):

    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
###################################################################
def loadJSON(path):

    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)
###################################################################
tr_df = R_DATA(tr_file)     #Loads training split
val_df = R_DATA(val_file)      #Validation split
test_df = R_DATA(tst_file)     #test split

tr_df = SUPERVISED_DF(tr_df)  #gets cleaned versions of the text section of the column
val_df = SUPERVISED_DF(val_df)
test_df = SUPERVISED_DF(test_df)

PRINT_LBL_DIST(tr_df, 'TRAIN')  #inspects class balance
PRINT_LBL_DIST(val_df, 'VALID')

tr_df.head(2) #shows first 2 rows of the processed version of train data. (text part needs to be clean version)
###################################################################
"""## Step 3: Logiscic Regression Models

Several Logistic Regression models are created to compare preprocessing and feature choices.

- tfidf_word_unigram: unigram with weak text cleaning.
- tfidf_word_uni_bigram: uni/bigram with weak text cleaning.
- tfidf_word_uni_bigram_strong_clean: uni/bigram with strong text cleaning.
- tfidf_word_char_mix: uni/bigram with weak text cleaning combined with character vectors.
"""
###################################################################
LR_EXPERIMENTS = [
    {
        'name': 'tfidf_word_unigram',   #uses only unigram word features
        'text_col': 'text_clean_basic', #light text cleaning
        'vectorizer_params': {
            'ngram_range': (1, 1),      #only single words
            'min_df': 2,                #ignores rare words
            'max_df': 0.98,             #ignores the words which are extremely frequent
            'sublinear_tf': True,
            'strip_accents': 'unicode'  #normalises accented characters
        },
        'model_params': {
            'C': 1.0,
            'max_iter': 2000,
            'solver': 'liblinear',
            'class_weight': 'balanced',
            'random_state': SEED
        }
    },
###################################################################
    {
        'name': 'tfidf_word_uni_bigram', # uses both unigram and bigram for capturing short words
        'text_col': 'text_clean_basic',  #Light text cleaning
        'vectorizer_params': {
            'ngram_range': (1, 2),       #uses both unigram and bigram
            'min_df': 2,
            'max_df': 0.98,
            'sublinear_tf': True,
            'strip_accents': 'unicode'
        },
        'model_params': {
            'C': 2.0,                    #slightly weaker regularivation
            'max_iter': 2000,
            'solver': 'liblinear',
            'class_weight': 'balanced',
            'random_state': SEED
        }
    },
###################################################################
    {
        'name': 'tfidf_word_uni_bigram_strong_clean',  #uses both uni and bigram
        'text_col': 'text_clean_strong',               #heavy text cleaning
        'vectorizer_params': {
            'ngram_range': (1, 2),
            'min_df': 2,
            'max_df': 0.98,
            'sublinear_tf': True,
            'strip_accents': 'unicode'
        },
        'model_params': {
            'C': 4.0,                                  #even weaker regularization
            'max_iter': 2000,
            'solver': 'liblinear',
            'class_weight': 'balanced',
            'random_state': SEED
        }
    },
###################################################################
    {
        'name': 'tfidf_word_char_mix',                #combines word and char features for richer representation
        'text_col': 'text_clean_basic',               #light text cleaning
        'vectorizer_params': {
            'ngram_range': (1, 2),                    #uses both unigram and bigram
            'min_df': 2,
            'max_df': 0.98,
            'sublinear_tf': True,
            'strip_accents': 'unicode',
            'analyzer': 'word'
        },
        'char_vectorizer_params': {
            'analyzer': 'char_wb',                    #characters n-grams within word boundaries
            'ngram_range': (3, 5),                    #captures short subword patterns
            'min_df': 2,                              #ignores rare char patterns
            'max_df': 0.98,
            'sublinear_tf': True,
            'strip_accents': 'unicode'
        },
        'model_params': {
            'C': 2.0,
            'max_iter': 2000,
            'solver': 'liblinear',
            'class_weight': 'balanced',
            'random_state': SEED
        }
    }
]

print('The num.  of LR experiments present are: ', len(LR_EXPERIMENTS))
###################################################################
"""## Step 4: Logiscic Regression Model Training

- Each LR model candidate is trained.
- valudation accuract and Macro F1 Scores are calculated.
"""
###################################################################
def TR_LR_CAND(tr_df, val_df, config):  #Trains LR model and evaluates it on the validation set i.e. the val_df set

    text_col = config['text_col']

    word_vectorizer = TfidfVectorizer(**config['vectorizer_params'])   #Builds TF-IDF vectorizer from config
    X_train_word = word_vectorizer.fit_transform(tr_df[text_col])   #fitson training text and transforms it into features
    X_val_word = word_vectorizer.transform(val_df[text_col])           # transforms validation text using the same fitted vectorizer

    vectorizer_bundle = {'word_vectorizer': word_vectorizer, 'use_char': False} #stores fitted version for reusing later
    X_train = X_train_word                                                      #starts with word-level features
    X_val = X_val_word

    if 'char_vectorizer_params' in config:                                       #builds second TF-IDF vectorizer for the character n-grams

        char_vectorizer = TfidfVectorizer(**config['char_vectorizer_params'])

        X_train_char = char_vectorizer.fit_transform(tr_df[text_col])         #fits char feeatures on training split
        X_val_char = char_vectorizer.transform(val_df[text_col])

        X_train = hstack([X_train_word, X_train_char])                           #merges word and char features for validation
        X_val = hstack([X_val_word, X_val_char])

        vectorizer_bundle['char_vectorizer'] = char_vectorizer                   #save character vectorizer
        vectorizer_bundle['use_char'] = True

    clf = LogisticRegression(**config['model_params'])                           #builds LR classifier from config
    clf.fit(X_train, tr_df['sentiment'])                                      #trains classifier

    val_pred = clf.predict(X_val)                                  #predict on validation
    val_acc = accuracy_score(val_df['sentiment'], val_pred)        #calc. accuracy
    val_f1 = CALC_MACRO_F1(val_df['sentiment'], val_pred)          #calc. macro F1

    result = {
        'name': config['name'],
        'text_col': text_col,
        'val_accuracy': float(val_acc),
        'val_macro_f1': float(val_f1),
        'predictions': val_pred.tolist(),
        'clf': clf,
        'vectorizer_bundle': vectorizer_bundle,
        'config': config
    }

    #print(result)
    return result

lrResults = []  #for storing LR candidate results

for abc in LR_EXPERIMENTS:

    print(f"\nTraining LR candidate: {abc['name']}")

    res = TR_LR_CAND(tr_df, val_df, abc)
    lrResults.append(res)

    print('val_accuracy =', round(res['val_accuracy'], 4))
    print('val_macro_f1 =', round(res['val_macro_f1'], 4))

lr_summary = pd.DataFrame([
    {
        'name': r['name'],
        'text_col': r['text_col'],
        'val_accuracy': r['val_accuracy'],
        'val_macro_f1': r['val_macro_f1']
    }
    for r in lrResults

]).sort_values(['val_macro_f1', 'val_accuracy'], ascending=False).reset_index(drop=True) #sorts LR results wrt Macro F1 then accuracy

#print(lrResults)
lr_summary
###################################################################
best_lr = sorted(lrResults, key=lambda x: (x['val_macro_f1'], x['val_accuracy']), reverse=True)[0]  #LR with best validation is selected

print('The Best Logistic Regression experiment is:', best_lr['name'])
print('Best Logistic Regression macro F1  :', round(best_lr['val_macro_f1'], 4))
print('Best Logistic Regression accuracy  :', round(best_lr['val_accuracy'], 4))
print('########################################################')

print('\nClassification report on validation set:')
print(classification_report(val_df['sentiment'], best_lr['predictions'], digits=4))

joblib.dump(best_lr['clf'], os.path.join(LR_MODEL_DIR, 'lr_model.joblib'))
joblib.dump(best_lr['vectorizer_bundle'], os.path.join(LR_MODEL_DIR, 'lr_vectorizers.joblib'))

saveJSON(
    {
        'best_experiment_name': best_lr['name'],
        'text_col': best_lr['text_col'],
        'val_accuracy': best_lr['val_accuracy'],
        'val_macro_f1': best_lr['val_macro_f1'],
        'config': best_lr['config']
    },
    os.path.join(LR_MODEL_DIR, 'lr_metadata.json')
)
print('########################################################')
print('Saved Logistic Regression artifacts to:', LR_MODEL_DIR)
###################################################################
def LOAD_LR_ARTIFACTS(model_dir):  #Loads saved LR model, vectorizer and metadata

    clf = joblib.load(os.path.join(model_dir, 'lr_model.joblib'))                      #trained LR classifier
    vectorizer_bundle = joblib.load(os.path.join(model_dir, 'lr_vectorizers.joblib'))  #fitted vectorizer
    metadata = loadJSON(os.path.join(model_dir, 'lr_metadata.json'))

    return clf, vectorizer_bundle, metadata
###################################################################
def TRANSFORM_TEXT_LR(df, vectorizer_bundle, text_col):                #transforms new text data into same feature space used during training

    X_word = vectorizer_bundle['word_vectorizer'].transform(df[text_col])

    if vectorizer_bundle.get('use_char', False):

        X_char = vectorizer_bundle['char_vectorizer'].transform(df[text_col])
        return hstack([X_word, X_char])

    #print(X_word)
    return X_word
###################################################################
def predLR(df, model_dir):  #Runs inference with saved LR model on any prepared dataframe

    clf, vectorizer_bundle, metadata = LOAD_LR_ARTIFACTS(model_dir) #loads all of the saved LR components
    X = TRANSFORM_TEXT_LR(df, vectorizer_bundle, metadata['text_col']) #transform text using correct txt column and vectorizers
    preds = clf.predict(X) #generates sentiment predictions

    return preds.tolist(), metadata
###################################################################
"""## Step 5: LLM Modeling
- Multiple open-source LLM candidates are prepared.
- 5 different prompts are created and tested for each LLM.
- The best LLM and the best prompt are selected based on the validation results.

LLM candidates:
- google/flan-t5-small
- google/flan-t5-base

Prompts:
- Prompt 1: "Classify the sentiment of this product review as positive or negative."
- Prompt 2: "Is this product review positive or negative?"
- Prompt 3: "Read this product review and return only one word: positive or negative."
- Prompt 4: "Determine the overall sentiment of this e-commerce review."
- Prompt 5: "For this product review, choose the final overall sentiment."
"""
###################################################################
LLM_MODEL_CANDIDATES = [
    'google/flan-t5-small',
    'google/flan-t5-base'
]

print('LLM candidates are: ', LLM_MODEL_CANDIDATES)

MAX_INPUT_CHARS = 512

if torch.cuda.is_available():
    BATCH_SIZE = 32  #can be increased if GPU is being used

else:
    BATCH_SIZE = 8

VALIDATION_SAMPLE_SIZE = 300

PROMPTS = {

    'out_label_Prompt_1': (
        "Classify the sentiment of this product review as positive or negative.\n\n"
        "Review: {text}\n\n"
        "Answer:"
    ),

    'out_label_Prompt_2': (
        "Is this product review positive or negative?\n\n"
        "Review: {text}\n\n"
        "Label:"
    ),

    'out_label_Prompt_3': (
        "Read this product review and return only one word: positive or negative.\n\n"
        "Review: {text}\n\n"
        "Sentiment:"
    ),

    'out_label_Prompt_4': (
        "Determine the overall sentiment of this e-commerce review.\n"
        "Return only positive or negative.\n\n"
        "Review: {text}\n\n"
        "Output:"
    ),

    'out_label_Prompt_5': (
        "For this product review, choose the final overall sentiment.\n"
        "Reply with one word only: positive or negative.\n\n"
        "Review: {text}\n\n"
        "Final sentiment:"
    )
}

print('batch size:', BATCH_SIZE)
print('validtion sample size:', VALIDATION_SAMPLE_SIZE)
print('num. of prompts:', len(PROMPTS))
###################################################################
def norm_model_dir_name(model_name):
    
    return model_name.replace('/', '__')
###################################################################
def loadLLM(model_name, llm_root_dir):

    local_model_dir = os.path.join(llm_root_dir, norm_model_dir_name(model_name))

    if os.path.exists(local_model_dir) and os.path.exists(os.path.join(local_model_dir, 'config.json')):

        print(f'Loading LLM from local directory: {local_model_dir}')

        tokenizer = AutoTokenizer.from_pretrained(local_model_dir)

        model = AutoModelForSeq2SeqLM.from_pretrained(
            local_model_dir,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )

    else:
        print(f'Downloading LLM from Hugging Face: {model_name}')

        tokenizer = AutoTokenizer.from_pretrained(model_name)

        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )

        os.makedirs(local_model_dir, exist_ok=True)
        tokenizer.save_pretrained(local_model_dir)
        model.save_pretrained(local_model_dir)
        print(f'Saved LLM locally to: {local_model_dir}')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    model.eval()

    #print(tokenizer)
    #print(model)
    #print(local_model_dir)

    return tokenizer, model, local_model_dir
###################################################################
def trim_review_for_llm(text, max_chars=MAX_INPUT_CHARS):  #for shorting long reviews before sending them to LLM

    text = CLEAN_BASIC(text)                               #Apllies light cleaning for shortening

    if len(text) <= max_chars:
        return text

    #print(text[:max_chars])
    return text[:max_chars]
###################################################################
def parseLLMlabel(text): #converts the raw model output into a clean label. (i.e. positive/negative)

    text = str(text).strip().lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = text.split()

    for tok in tokens:

        if tok in ['positive', 'negative']:

            return tok

    joined = ' '.join(tokens)

    if 'not positive' in joined:
        return 'negative'

    if 'not negative' in joined:
        return 'positive'

    positive_stuff = {'positive', 'good', 'great', 'excellent', 'satisfied', 'happy', 'recommend', 'love'} #cue words
    negative_stuff = {'negative', 'bad', 'poor', 'terrible', 'disappointed', 'broken', 'worse', 'hate'}

    if any(tok in positive_stuff for tok in tokens):
        return 'positive'

    if any(tok in negative_stuff for tok in tokens):
        return 'negative'

    return 'negative' # default if the output is still ambigous
###################################################################
def generateBatchLabels(review_texts, prompt_template, tokenizer, model, batch_size=BATCH_SIZE): #runs the batched LLM inference


    all_labels = []      #Stores the parsed pos/neg labels
    all_raw_outputs = [] #raw model outputs for inspection

    prompts = [prompt_template.format(text=trim_review_for_llm(t)) for t in review_texts]

    for start in range(0, len(prompts), batch_size):

        batchPrompts = prompts[start:start + batch_size]   #slices full prompt lst into batches

        inputs = tokenizer(
            batchPrompts,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=512
        )

        inputs = {k: v.to(model.device) for k, v in inputs.items()}   #for moving tokenized tensorts to model device

        with torch.no_grad():             #generates short answer for each prompt
            outputs = model.generate(
                **inputs,
                max_new_tokens=3,
                do_sample=False
            )

        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True) #transformes tokens back to text

        for item in decoded:
            all_raw_outputs.append(item)            #saves raw output
            all_labels.append(parseLLMlabel(item))  #parses raw output into final sentiment label

    #print(all_raw_outputs)
    #print(all_labels)

    return all_labels, all_raw_outputs
###################################################################
def buildValidSample(df, sample_size=VALIDATION_SAMPLE_SIZE, seed=SEED):  #for building smaller stratified validation subset

    if sample_size >= len(df):
        return df.copy().reset_index(drop=True)    #returns full valid set if its small enoguh

    sampled = (                                    #sample from each class so that the subst stays balanced
        df.groupby('sentiment', group_keys=False)
          .apply(lambda x: x.sample(n=min(len(x), sample_size // 2), random_state=seed))
          .reset_index(drop=True)
    )

    if len(sampled) < sample_size:

        remaining = df.drop(sampled.index, errors='ignore')                       #takes rest of the rows
        extra_n = min(sample_size - len(sampled), len(remaining))                 #number of rows still needed

        if extra_n > 0:
            extra = remaining.sample(n=extra_n, random_state=seed)                #randomly sample remaining extra rows
            sampled = pd.concat([sampled, extra], axis=0).reset_index(drop=True)  #adds extra rows to reach target size

    return sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)     #huffles the final sample for fairness sake
###################################################################
"""##Step 6: LLM and Prompt Evaluation
- Each LLM candidate is tested on the validation sample.
- For each LLM, 5 different prompts are evaluated.
- Accuracy and Macro F1 scores are calculated.
- The best LLM and the best prompt are selected based on the validation results.
"""
###################################################################
val_prompt_df = buildValidSample(val_df, sample_size=VALIDATION_SAMPLE_SIZE, seed=SEED)  #smaller valid. subset for prompt selection

def evalLLMs(val_df_subset, model_names, prompts, llm_root_dir):
    all_llm_results = []

    for model_name in model_names:
        print('\n' + '=' * 80)
        print(f'evaluating the LLM candidate: {model_name}')
        print('=' * 80)

        tokenizer, llm_model, local_model_dir = loadLLM(model_name, llm_root_dir)

        prompt_results = evalValidPrompts(val_df_subset, prompts, tokenizer, llm_model)

        prompt_summary_df = pd.DataFrame([
            {
                'llm_model_name': model_name,
                'prompt_name': k,
                'val_accuracy': v['val_accuracy'],
                'val_macro_f1': v['val_macro_f1'],
                'elapsed_seconds': v['elapsed_seconds']
            }
            for k, v in prompt_results.items()
        ]).sort_values(['val_macro_f1', 'val_accuracy'], ascending=False).reset_index(drop=True)

        best_row = prompt_summary_df.iloc[0].to_dict()

        all_llm_results.append({
            'llm_model_name': model_name,
            'local_model_dir': local_model_dir,
            'prompt_results': prompt_results,
            'prompt_summary_df': prompt_summary_df,
            'best_prompt_name': best_row['prompt_name'],
            'best_val_accuracy': float(best_row['val_accuracy']),
            'best_val_macro_f1': float(best_row['val_macro_f1'])
        })

        del tokenizer
        del llm_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    #print(all_llm_results)
    return all_llm_results

print('Validation smple size used for the prompt selection:', len(val_prompt_df))
print(val_prompt_df['sentiment'].value_counts())
###################################################################
def evalValidPrompts(val_df_subset, prompts, tokenizer, model): #checks prompt variants on validation subset

    results = {} #stores one result dict. per prompt

    for prompt_name, prompt_template in prompts.items():

        start_time = time.time()
        print(f"\nevaluating: {prompt_name} ...")

        preds, raw_outputs = generateBatchLabels(              #runs batched prompting on the validation subset
            review_texts=val_df_subset['text_raw'].tolist(),
            prompt_template=prompt_template,
            tokenizer=tokenizer,
            model=model,
            batch_size=BATCH_SIZE
        ) 

        acc = accuracy_score(val_df_subset['sentiment'], preds)
        macro_f1 = CALC_MACRO_F1(val_df_subset['sentiment'], preds)
        elapsed = time.time() - start_time

        results[prompt_name] = {
            'predictions': preds,
            'raw_outputs_preview': raw_outputs[:20],  # A small preview
            'val_accuracy': float(acc),
            'val_macro_f1': float(macro_f1),
            'elapsed_seconds': float(elapsed),
            'prompt_template': prompt_template
        }

        print(f"  validation accuracy = {acc:.4f}")
        print(f"  validation macro F1 = {macro_f1:.4f}")
        print(f"  elapsed_sec  = {elapsed:.2f}")

    #print(result)

    return results
###################################################################
all_llm_results = evalLLMs(
    val_df_subset=val_prompt_df,
    model_names=LLM_MODEL_CANDIDATES,
    prompts=PROMPTS,
    llm_root_dir=LLM_MODEL_DIR
)

llm_selection_rows = []

for item in all_llm_results:
    llm_selection_rows.append({
        'llm_model_name': item['llm_model_name'],
        'best_prompt_name': item['best_prompt_name'],
        'best_val_accuracy': item['best_val_accuracy'],
        'best_val_macro_f1': item['best_val_macro_f1']
    })

llm_selection_summary = pd.DataFrame(llm_selection_rows).sort_values(
    ['best_val_macro_f1', 'best_val_accuracy'],
    ascending=False
).reset_index(drop=True)

print('##########################################')
print('\nLLM selection summary:')
print(llm_selection_summary)

bestLLMmodel = llm_selection_summary.iloc[0]['llm_model_name']

best_llm_result = None

for item in all_llm_results:
    if item['llm_model_name'] == bestLLMmodel:
        best_llm_result = item
        break

best_prompt_name = best_llm_result['best_prompt_name']
prompt_val_results = best_llm_result['prompt_results']
prompt_summary = best_llm_result['prompt_summary_df']

print('\nBest LLM selected:', bestLLMmodel)
print('Best prompt selected:', best_prompt_name)

llm_metadata = {
    'llm_candidates': LLM_MODEL_CANDIDATES,
    'selected_llm_model_name': bestLLMmodel,
    'selected_local_model_dir': best_llm_result['local_model_dir'],
    'batch_size': BATCH_SIZE,
    'validation_sample_size': len(val_prompt_df),
    'best_prompt_name': best_prompt_name,
    'llm_selection_summary': llm_selection_summary.to_dict(orient='records'),
    'selected_prompt_results': {
        k: {
            'val_accuracy': v['val_accuracy'],
            'val_macro_f1': v['val_macro_f1'],
            'elapsed_seconds': v['elapsed_seconds'],
            'prompt_template': v['prompt_template']
        }
        for k, v in prompt_val_results.items()
    }
}

saveJSON(llm_metadata, os.path.join(LLM_MODEL_DIR, 'llm_prompt_metadata.json'))
print('Saved LLM metadata to:', LLM_MODEL_DIR)

lr_test_preds, lr_meta = predLR(test_df, LR_MODEL_DIR)

tokenizer, llm_model, selected_local_model_dir = loadLLM(bestLLMmodel, LLM_MODEL_DIR)
print('selected LLM reloaded for test inference:', bestLLMmodel)
print('selected LLM local directory:', selected_local_model_dir)
print('model device:', next(llm_model.parameters()).device)

###################################################################
"""##Step 7: Test Prediction
- The best Logistic Regression setup is used to generate predictions for the test set.
- The LLM model also generates predictions for the test set using all 5 prompts.
- These predictions will later be combined into the final submission file.
"""
###################################################################
def predTestAllPrompts(test_df, prompts, tokenizer, model): #runs all prompts on test sets

    allPreds = {} #fr storing each promt predictions

    for prompt_name, prompt_template in prompts.items():
        print(f"\nRunning test inference for {prompt_name} ...")

        preds, _ = generateBatchLabels(                    #generates batched test predictions (for one prompt)
            review_texts=test_df['text_raw'].tolist(),
            prompt_template=prompt_template,
            tokenizer=tokenizer,
            model=model,
            batch_size=BATCH_SIZE
        )

        allPreds[prompt_name] = preds                      #saves prompt's pred. list

        print(f" completed {prompt_name} -> {len(preds)} predictions")

    #print(allPreds)
    return allPreds
###################################################################
prompt_test_preds = predTestAllPrompts(test_df, PROMPTS, tokenizer, llm_model) #runs full test set through each prompt
{key: len(val) for key, val in prompt_test_preds.items()}

###################################################################
def finalTestOut(raw_test_df, lr_preds, prompt_preds_dict):  #for building final submission file

    out_df = raw_test_df.copy()

    legacy_cols = ['out_label_model_1', 'out_label_model_2']

    for col in legacy_cols:

        if col in out_df.columns:

            out_df = out_df.drop(columns=[col]) #removes old placefolder if it exists

    keep_cols = [c for c in ['text', 'data_id'] if c in out_df.columns]
    out_df = out_df[keep_cols].copy()

    out_df['out_label_LR'] = lr_preds
    out_df['out_label_Prompt_1'] = prompt_preds_dict['out_label_Prompt_1']
    out_df['out_label_Prompt_2'] = prompt_preds_dict['out_label_Prompt_2']
    out_df['out_label_Prompt_3'] = prompt_preds_dict['out_label_Prompt_3']
    out_df['out_label_Prompt_4'] = prompt_preds_dict['out_label_Prompt_4']
    out_df['out_label_Prompt_5'] = prompt_preds_dict['out_label_Prompt_5']

    #print(out_df)
    return out_df

final_test_df = finalTestOut(pd.read_csv(tst_file), lr_test_preds, prompt_test_preds) #final output file
final_test_df.head()
###################################################################
"""#Step 8: Final Output Creation
- A final test.csv file is created in the required assignment format.
- The file includes the original test columns and the output columns for LR and - all 5 prompts.
"""
###################################################################
final_test_output_path = os.path.join(OUTPUT_PATH, 'test.csv') #final submission path
final_test_df.to_csv(final_test_output_path, index=False)

print('sved the final submission file to:', final_test_output_path)
print('\nFinal columns:', list(final_test_df.columns))
print('Final shape: ', final_test_df.shape)

lr_summary_path = os.path.join(OUTPUT_PATH, 'lr_validation_summary.csv') #path for saving LR comparison table
prompt_summary_path = os.path.join(OUTPUT_PATH, 'prompt_validation_summary.csv') #path of prompt compatison table

llm_selection_summary_path = os.path.join(OUTPUT_PATH, 'llm_selection_summary.csv')
llm_selection_summary.to_csv(llm_selection_summary_path, index=False)
print('Saved: ', llm_selection_summary_path)

lr_summary.to_csv(lr_summary_path, index=False)
prompt_summary.to_csv(prompt_summary_path, index=False)

print('Saved: ', lr_summary_path)
print('Saved: ', prompt_summary_path)

###################################################################
def collectValidExamples(val_df_subset, best_lr_preds, best_prompt_preds, n_each_group=2): #usd for collecting examples for qualitative analysis

    temp = val_df_subset[['text_raw', 'sentiment']].copy().reset_index(drop=True)
    temp['lr_pred'] = best_lr_preds[:len(temp)]
    temp['best_prompt_pred'] = best_prompt_preds[:len(temp)]

    bothCorrect = temp[(temp['lr_pred'] == temp['sentiment']) & (temp['best_prompt_pred'] == temp['sentiment'])] # Cases where both models are correct
    lrCorrect = temp[(temp['lr_pred'] == temp['sentiment']) & (temp['best_prompt_pred'] != temp['sentiment'])] # Cases where only LR is correct
    llmCorrect = temp[(temp['lr_pred'] != temp['sentiment']) & (temp['best_prompt_pred'] == temp['sentiment'])] # Cases where only LLM is correct
    bothWrong = temp[(temp['lr_pred'] != temp['sentiment']) & (temp['best_prompt_pred'] != temp['sentiment'])]  #Cases where both morels are wrong

    selected = pd.concat([
        bothCorrect.head(n_each_group),
        lrCorrect.head(n_each_group),
        llmCorrect.head(n_each_group),
        bothWrong.head(n_each_group)
    ], axis=0).drop_duplicates().reset_index(drop=True)

    #print(selected)
    return selected
###################################################################
lrSubsetPreds, _ = predLR(val_prompt_df, LR_MODEL_DIR)
bestPromptValPreds = prompt_val_results[best_prompt_name]['predictions']

interesting_examples_df = collectValidExamples(
    val_prompt_df,
    lrSubsetPreds,
    bestPromptValPreds,
    n_each_group=2
)

interesting_examples_path = os.path.join(OUTPUT_PATH, 'interesting_validation_examples.csv') #path for saving .csv
interesting_examples_df.to_csv(interesting_examples_path, index=False)

interesting_examples_df
###################################################################
del tokenizer                       #for deleting tokenizer obj. in order to free memory

if 'llm_model' in globals():

    del llm_model

gc.collect()                        #python garbage collection

if torch.cuda.is_available():
    torch.cuda.empty_cache()        #clears cached GPU memory if CUDA is being used

print('Done.')