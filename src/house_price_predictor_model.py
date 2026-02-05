import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

# -------------------------------------------------------------------
# FILE NAMES FOR SAVED ARTIFACTS
# -------------------------------------------------------------------
MODEL_FILE = "model.pkl"       # trained RandomForest model
PIPELINE_FILE = "pipeline.pkl" # preprocessing pipeline


# -------------------------------------------------------------------
# FUNCTION TO BUILD THE PREPROCESSING PIPELINE
# -------------------------------------------------------------------
def build_pipeline(num_attribs, cat_attribs):
    """
    Builds a preprocessing pipeline for numerical and categorical features.
    - num_attribs: list of names of numerical columns
    - cat_attribs: list of names of categorical columns
    """

    # Pipeline for numerical features:
    # 1) Impute missing values with median
    # 2) Standardize features to zero mean / unit variance
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Pipeline for categorical features:
    # 1) One-hot encode categories
    #    (handle_unknown='ignore' to avoid errors on unseen categories)
    cat_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine numerical and categorical pipelines into a single transformer
    # ColumnTransformer applies each pipeline to its corresponding columns
    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attribs),
        ("cat", cat_pipeline, cat_attribs)
    ])

    return full_pipeline


# -------------------------------------------------------------------
# TRAINING PHASE (if model does not exist)
# -------------------------------------------------------------------
if not os.path.exists(MODEL_FILE):
    # Read the raw housing data
    housing = pd.read_csv(r"C:\Users\natha\Projects_ML\California House price predictor\backend\housing.csv")

    # Create an income category attribute for stratified sampling
    housing['income_cat'] = pd.cut(
        housing["median_income"],
        bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
        labels=[1, 2, 3, 4, 5]
    )

    # Stratified split based on income_cat to preserve distribution
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

    for train_index, test_index in split.split(housing, housing['income_cat']):
        # Save the test set (without income_cat) as input.csv for later inference
        housing.loc[test_index].drop(["income_cat"], axis=1).to_csv("input.csv", index=False)

        # Keep only the training split and drop income_cat helper column
        housing = housing.loc[train_index].drop("income_cat", axis=1)

    # Separate target variable (labels) and features
    housing_labels = housing["median_house_value"].copy()
    housing_features = housing.drop("median_house_value", axis=1)

    # Identify numerical and categorical attributes
    num_attribs = housing_features.drop("ocean_proximity", axis=1).columns.tolist()
    cat_attribs = ["ocean_proximity"]

    # Build preprocessing pipeline
    pipeline = build_pipeline(num_attribs, cat_attribs)

    # Fit the pipeline on training features and transform them
    housing_prepared = pipeline.fit_transform(housing_features)

    # Initialize and train the RandomForest regression model
    model = RandomForestRegressor(random_state=42)
    model.fit(housing_prepared, housing_labels)

    # Save trained model and fitted pipeline to disk
    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)

    print("Model trained and saved.")

# -------------------------------------------------------------------
# INFERENCE PHASE (if model already exists)
# -------------------------------------------------------------------
else:
    # Load trained model and preprocessing pipeline
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

    # ---------------------------------------------------------------
    # ENSURE input.csv EXISTS (create a sample if missing)
    # ---------------------------------------------------------------
    if not os.path.exists("input.csv"):
        print("input.csv not found. Creating a sample from housing.csv...")

        # Load raw data
        raw_data = pd.read_csv("housing.csv")

        # Take first 10 rows and drop the target column
        sample_input = raw_data.head(10).drop("median_house_value", axis=1)

        # Save as input.csv for prediction
        sample_input.to_csv("input.csv", index=False)

    # ---------------------------------------------------------------
    # RUN PREDICTIONS ON input.csv
    # ---------------------------------------------------------------
    # Load input data (no target column expected)
    input_data = pd.read_csv("input.csv")

    # Apply the same preprocessing steps as during training
    transformed_input = pipeline.transform(input_data)

    # Predict median house value using the trained model
    predictions = model.predict(transformed_input)

    # Attach predictions as a new column
    input_data["median_house_value"] = predictions

    # Save results to output.csv
    input_data.to_csv("output.csv", index=False)
    print("Inference complete. Results saved to output.csv")
