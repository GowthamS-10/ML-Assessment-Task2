# Assessment Task 2: Preprocessing, Features, and Pipeline

Run `py -m pip install -r requirements.txt`, then `py "Assessment Task2.py"` from this folder.

The script uses a reproducible synthetic loan-approval dataset because no trainer-provided file was supplied. Its `RandomForestClassifier` pipeline creates application year/month, income-to-loan ratio, log-income, and log-loan features. Numeric, nominal categorical, and ordered education columns have separate preprocessing branches in a `ColumnTransformer` inside the model pipeline.

The script compares median and KNN numeric imputation with five-fold cross-validation. Imputation, encoding, scaling, and feature engineering remain inside the pipeline so each CV fold fits preprocessing only on its training portion. The higher-CV-accuracy pipeline is fit on the training split, saved to `artifacts/loan_approval_pipeline.joblib`, loaded again, and used to predict three raw input rows.
