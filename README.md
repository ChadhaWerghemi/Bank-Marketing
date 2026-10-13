Bank Marketing: Term Deposit Prediction

A machine learning project that predicts whether a bank client will subscribe to a term deposit after a marketing campaign. Six classification models are compared in a Jupyter notebook, and the best one (XGBoost) powers a Streamlit web app where you can tune the model's parameters and test predictions on a client profile.

Dataset
Source: UCI Bank Marketing dataset (balanced version from Kaggle)
Size: 11,162 clients, 17 columns (16 client and campaign features plus the deposit target)
Target: deposit (yes / no), about 47% yes and 53% no
Features include: age, job, marital status, education, balance, housing and personal loans, contact type, call duration, number of contacts, previous campaign outcome
What the notebook does (main.ipynb)
Loads and explores the data (no missing values; class balance check)
Cleans it (drops pdays, which is redundant with previous)
Explores subscription rates by job, marital status, education, contact type, month and previous outcome
Encodes categorical features and scales numeric ones with Min-Max scaling
Compares six classifiers with 5-fold cross-validation, with SMOTE oversampling applied inside each fold
Evaluates the best model on a held-out test set, with a confusion matrix, ROC curves, feature importance and a threshold analysis
Translates the results into a business interpretation
Results

5-fold cross-validation on the training set:

Model	Recall	F1
XGBoost	0.879	0.854
Random Forest	0.879	0.848
SVM	0.823	0.826
Logistic Regression	0.801	0.811
Decision Tree	0.765	0.771
K-Nearest Neighbors	0.693	0.717

XGBoost on the held-out test set (1,117 clients, threshold 0.5):

Accuracy	Recall	Precision	F1
0.868	0.900	0.834	0.865

The model finds about 90% of the clients who actually subscribe, and about 17% of the clients it flags turn out not to subscribe. The previous campaign outcome, the contact type, the month and the call duration are among the most influential features. Lowering the decision threshold finds more subscribers but means more unnecessary calls, so the right value depends on the campaign budget.

The web app (app.py)

A Streamlit app that trains an XGBoost model when it starts and lets you:

Adjust the test split size, decision threshold and random seed
Tune XGBoost hyperparameters: n_estimators, max_depth, learning_rate, min_child_weight, subsample, colsample_bytree
See accuracy, recall, precision and F1 on the test split, plus the top 5 most important features
Enter a client's contact type, housing loan, call duration, previous outcome and number of previous contacts, then get the predicted probability of subscribing and a Yes/No decision

Features you don't enter are filled with the dataset's median (numeric) or most common value (categorical).

Getting started
bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPO.git
cd YOUR-REPO
pip install -r requirements.txt
streamlit run app.py

bank.csv must be in the same folder as app.py. To explore the analysis, open main.ipynb in Jupyter or VS Code.

Tech stack

Python, pandas, NumPy, scikit-learn, imbalanced-learn (SMOTE), XGBoost, Streamlit, matplotlib, seaborn

Limitations
duration (call length) is only known after a call ends, so a model that uses it can't be used to decide whom to call beforehand.
The dataset is a balanced version of the original, so real campaign data, where far fewer clients subscribe, would give lower precision.
The app's model is retrained on each run with simplified encoding, so its numbers can differ slightly from the notebook's.
Authors

Chadha Werghemi and Bochra Messaoud 

This project was developed for academic purposes.
