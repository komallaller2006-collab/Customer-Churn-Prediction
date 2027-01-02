import pickle

def load_model(path):
    with open(path, "rb") as model_file:
        return pickle.load(model_file)

def predict_customer(
    model,
    data
):
    prediction = model.predict(
        data
    )
    probability = model.predict_proba(
        data
    )[0][1]
    return prediction, probability