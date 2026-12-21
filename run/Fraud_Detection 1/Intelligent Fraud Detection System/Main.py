#======================= IMPORT PACKAGES =============================

import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')
from sklearn import preprocessing, metrics
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier


#===================== 1. DATA SELECTION ==============================
# NOTE: the old code used only the first 20,000 rows, which contain just
# 81 fraud cases (0.4 %). The model therefore almost never learned what
# fraud looks like and kept answering "Legitimate".
# Now: read the WHOLE file in chunks, keep EVERY fraud row and a random
# sample of normal rows, so the model sees plenty of fraud examples.

CSV_FILE = "Synthetic_Financial_datasets_log.csv"
NORMAL_SAMPLE = 100000          # how many legitimate rows to keep

print("------------------------------------")
print(" 1.Data Selection ")
print("------------------------------------")

total_rows = 0
fraud_parts, normal_parts = [], []
for chunk in pd.read_csv(CSV_FILE, chunksize=500000):
    total_rows += len(chunk)
    fraud_parts.append(chunk[chunk['isFraud'] == 1])
    normal_parts.append(chunk[chunk['isFraud'] == 0])

fraud_df = pd.concat(fraud_parts)
normal_df = pd.concat(normal_parts).sample(n=NORMAL_SAMPLE, random_state=1)
data_frame = pd.concat([fraud_df, normal_df]).sample(frac=1, random_state=1).reset_index(drop=True)

print("Rows in full file        :", total_rows)
print("Fraud rows used          :", len(fraud_df))
print("Legitimate rows used     :", len(normal_df))
print()
print(data_frame.head(10))


#=====================  2.DATA PREPROCESSING ==========================

print("-------------------------------------------------------")
print("                    2.Preprocessing                  ")
print("-------------------------------------------------------")
print("Missing values:")
print(data_frame.isnull().sum())

# --- LABEL ENCODING of transaction type (same fixed order used in app.py)
type_encoder = preprocessing.LabelEncoder()
type_encoder.fit(["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"])
data_frame['type'] = type_encoder.transform(data_frame['type'])

# --- FEATURE ENGINEERING: balance mismatch.
# In a genuine transaction the balances change by exactly the amount sent.
# Fraud usually breaks this rule, so these two columns are very strong hints.
data_frame['errorBalanceOrig'] = data_frame['newbalanceOrig'] + data_frame['amount'] - data_frame['oldbalanceOrg']
data_frame['errorBalanceDest'] = data_frame['oldbalanceDest'] + data_frame['amount'] - data_frame['newbalanceDest']

# Account-name columns are just random IDs (they do not help) -> not used.
FEATURES = ['step', 'type', 'amount', 'oldbalanceOrg', 'newbalanceOrig',
            'oldbalanceDest', 'newbalanceDest', 'errorBalanceOrig', 'errorBalanceDest']


#=============================== 3. DATA SPLITTING ============================

X = data_frame[FEATURES]
y = data_frame['isFraud']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=1, stratify=y)

print("-------------------------------------------------------------")
print(" Data Splitting ")
print("-------------------------------------------------------------")
print("Total No.of data's in dataset: ", data_frame.shape[0])
print("Total No.of training data's  : ", X_train.shape[0])
print("Total No.of testing data's   : ", X_test.shape[0])


#-------------------------- CLASSIFICATION  --------------------------------

def evaluate(name, model):
    pred = model.predict(X_test)
    acc = metrics.accuracy_score(y_test, pred) * 100
    print("---------------------------------------------")
    print("   Classification - " + name)
    print("---------------------------------------------")
    print("1) Accuracy   = ", acc)
    print("2) Error Rate = ", 100 - acc)
    print("3) Classification Report =")
    print(metrics.classification_report(y_test, pred, target_names=['Legitimate', 'Fraud']))
    print("4) Confusion Matrix =")
    print(metrics.confusion_matrix(y_test, pred))


# ---- RANDOM FOREST  (class_weight='balanced' -> fraud cases are not ignored)
rf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2,
                            class_weight='balanced', random_state=1, n_jobs=-1)
rf.fit(X_train, y_train)
evaluate("RandomForest Classifier", rf)

with open('model_rf.pickle', 'wb') as f:
    pickle.dump({'model': rf, 'type_encoder': type_encoder, 'features': FEATURES}, f)


# ---- DECISION TREE
dt = DecisionTreeClassifier(class_weight='balanced', random_state=1)
dt.fit(X_train, y_train)
evaluate("Decision Tree Classifier", dt)

with open('model_dt.pickle', 'wb') as f:
    pickle.dump({'model': dt, 'type_encoder': type_encoder, 'features': FEATURES}, f)

print()
print("Models saved: model_rf.pickle, model_dt.pickle")
