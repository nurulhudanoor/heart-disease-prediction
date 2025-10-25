from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
import os
from .schemas import PredictionInput, PredictionResponse, ModelInfo, HealthResponse

# Initialize FastAPI app
app = FastAPI(
    title="Heart Disease Prediction API",
    description="A simple API for predicting heart disease using machine learning",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and feature names
model = None
feature_names = None
model_accuracy = 0.85  # Default accuracy, will be updated if model is loaded


@app.on_event("startup")
async def load_model():
    """Load the trained model and feature names on startup"""
    global model, feature_names, model_accuracy
    try:
        model = joblib.load('model/heart_model.joblib')
        feature_names = joblib.load('model/feature_names.joblib')
        print("Model and feature names loaded successfully!")

        # For demo purposes, we'll set a default accuracy
        # In a real scenario, you might want to calculate this during training
        model_accuracy = 0.85

    except Exception as e:
        print(f"Error loading model: {e}")
        # For deployment, you might want to raise an exception
        # or implement a fallback mechanism


@app.get("/", include_in_schema=False)
async def root():
    return {"message": "Heart Disease Prediction API"}


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    status = "healthy" if model is not None else "unhealthy"
    message = "Model is loaded and ready" if model is not None else "Model not loaded"
    return HealthResponse(status=status, message=message)


@app.get("/info", response_model=ModelInfo)
async def model_info():
    """Get model information"""
    if model is None or feature_names is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return ModelInfo(
        model_type=type(model).__name__,
        feature_names=feature_names,
        accuracy=model_accuracy
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(input_data: PredictionInput):
    """Make a prediction for heart disease"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Convert input data to numpy array in the correct feature order
        input_features = np.array([[
            input_data.age, input_data.sex, input_data.cp, input_data.trestbps,
            input_data.chol, input_data.fbs, input_data.restecg, input_data.thalach,
            input_data.exang, input_data.oldpeak, input_data.slope, input_data.ca,
            input_data.thal
        ]])

        # Make prediction
        prediction = model.predict(input_features)[0]
        probability = model.predict_proba(input_features)[0][1]

        return PredictionResponse(
            heart_disease=bool(prediction),
            probability=float(probability)
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error making prediction: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)