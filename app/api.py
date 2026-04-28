import os
import joblib
import numpy as np

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import PlayerInput, RecommendationRequest
from app.recommender import recommend_players


app = FastAPI(title="AI Transfer Scout")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


BASE_DIR = os.path.dirname(__file__)

value_model = joblib.load(
    os.path.join(BASE_DIR,"../models/value_model.pkl")
)

risk_bundle = joblib.load(
    os.path.join(BASE_DIR,"../models/risk_model.pkl")
)

risk_model = risk_bundle["model"]
encoder = risk_bundle["encoder"]


@app.get("/")
def home():
    return {"status":"healthy"}


@app.post("/predict-value")
def predict_value(player: PlayerInput):

    data=np.array([[
        player.age,
        player.overall_rating,
        player.potential_rating,
        player.matches_played,
        player.goals,
        player.assists,
        player.minutes_played,
        player.contract_years_left,
        player.injury_prone
    ]])

    pred=value_model.predict(data)[0]

    return {
        "predicted_market_value": round(float(pred),2)
    }


@app.post("/predict-risk")
def predict_risk(player: PlayerInput):

    data=np.array([[
        player.age,
        player.overall_rating,
        player.potential_rating,
        player.goals,
        player.assists,
        player.contract_years_left,
        player.injury_prone
    ]])

    pred=risk_model.predict(data)

    label=encoder.inverse_transform(pred)[0]

    return {
        "transfer_risk":label
    }


@app.post("/recommend")
def recommend(req: RecommendationRequest):

    results=recommend_players(
        req.position,
        req.budget,
        req.max_age
    )

    return {
        "recommended_targets":results
    }