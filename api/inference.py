import pickle, pathlib

MODEL_PATH = pathlib.Path(__file__).resolve().parents[1] / "models" / "model.pkl"

class OffenseModel:
    def __init__(self):
        with open(MODEL_PATH, "rb") as f:
            obj = pickle.load(f)
        self.pipeline = obj["pipeline"]
        self.threshold = float(obj["threshold"])

    def predict(self, text: str):
        proba = float(self.pipeline.predict_proba([text])[0][1])
        return int(proba >= self.threshold), proba

model = OffenseModel()
