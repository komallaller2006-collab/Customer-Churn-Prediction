import pickle
from pathlib import Path

from sklearn.linear_model import LogisticRegression


def train_model(
    X_train,
    y_train
):
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(
        X_train,
        y_train
    )
    return model
def save_model(
    model,
    path
):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as model_file:
        pickle.dump(model, model_file)