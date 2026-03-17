from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import pickle
import pandas as pd
import os

app = FastAPI()

# Enable CORS for the frontend to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# load trained model
model = pickle.load(open("fake_account_model.pkl", "rb"))

# Serve the static UI files from the frontend folder
frontend_path = os.path.join(os.path.dirname(__file__), "frontend")
app.mount("/static", StaticFiles(directory=frontend_path), name="static")

@app.get("/")
def home():
    # Return the index.html directly from the frontend directory on Root
    return FileResponse(os.path.join(frontend_path, "index.html"))

@app.post("/api/predict")
def predict(data: dict):

    # Ensure correct feature order matching the trained model's dataframe
    ordered_data = {
        "edge_followed_by": data.get("edge_followed_by", 0),
        "edge_follow": data.get("edge_follow", 0),
        "username_length": data.get("username_length", 0),
        "username_has_number": data.get("username_has_number", 0),
        "full_name_has_number": data.get("full_name_has_number", 0),
        "full_name_length": data.get("full_name_length", 0),
        "is_private": data.get("is_private", 0),
        "is_joined_recently": data.get("is_joined_recently", 0),
        "has_channel": data.get("has_channel", 0),
        "is_business_account": data.get("is_business_account", 0),
        "has_guides": data.get("has_guides", 0),
        "has_external_url": data.get("has_external_url", 0)
    }

    df = pd.DataFrame([ordered_data])

    prediction = model.predict(df)[0]
    probability = float(model.predict_proba(df)[0][1])

    if prediction == 1:
        result = "Fake Account"
    else:
        result = "Real Account"

    return {
        "prediction": result,
        "probability": probability,
        "is_fake": bool(prediction == 1)
    }