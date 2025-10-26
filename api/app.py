from fastapi import FastAPI, HTTPException
from api.schema import PredictRequest, PredictResponse
from api.inference import model

app = FastAPI(title="Tweet Offense API", version="1.0.0")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty text")
    label, score = model.predict(text)
    return PredictResponse(label=label, score=score, threshold=model.threshold)
