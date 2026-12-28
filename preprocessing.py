import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


def load_data(path):
    return pd.read_csv(path)

def clean_data(df):
    df = df.copy()
    if "Churn Label" in df.columns:
        df["Churn"] = df["Churn Label"].map({"Yes": 1, "No": 0})
    elif "Churn" in df.columns:
        df["Churn"] = df["Churn"].replace({"Yes": 1, "No": 0})
    return df

def split_data(df):
    X = df.drop("Churn", axis=1)
    y = df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    return X_train, X_test, y_train, y_test

def preprocess_features(X_train, X_test):
    categorical = X_train.select_dtypes(include="object").columns
    numerical = X_train.select_dtypes(exclude="object").columns
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
        ]
    )
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    return X_train_processed, X_test_processed, preprocessor