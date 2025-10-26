from pydantic import BaseModel, Field

class PredictRequest(BaseModel):
    text: str = Field(min_length=1, description="Tweet metni")

class PredictResponse(BaseModel):
    label: int          # 0=proper, 1=foul
    score: float        # foul olasılığı
    threshold: float
