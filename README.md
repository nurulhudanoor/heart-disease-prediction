# Heart Disease Prediction API

A FastAPI application for predicting heart disease using machine learning, containerized with Docker and deployed on Render.

## Features

- FastAPI with automatic Swagger documentation
- Random Forest classifier for heart disease prediction
- Docker containerization
- Health check and model info endpoints
- Ready for deployment on Render

## Project Structure
heart-disease-prediction/ 
├── app/ # FastAPI application
├── model/ # ML model training and saved model
├── requirements.txt # Python dependencies
├── Dockerfile # Docker configuration
├── docker-compose.yml # Docker Compose configuration
└── README.md # Project documentation


## Setup Instructions

### Prerequisites

- Python 3.11+
- Docker and Docker Compose
- Heart Disease dataset (heart.csv from Kaggle)

### Local Development

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd heart-disease-prediction
   ```
### Download the dataset

- Download heart.csv from Kaggle
- Place it in the project root directory

### Train the model
   ```bash
   python model/train_model.py
   ```
### Install dependencies and run locally
   ```bash
   pip install -r requirements.txt
   uvicorn app.main:app --reload
   ```
## Docker Deployment
### Build and run with Docker Compose
   ```bash
   docker-compose build
   docker-compose up
   ```

### Access the API
- API: http://localhost:8000
- Documentation: http://localhost:8000/docs
- Health check: http://localhost:8000/health

## API Endpoints
- GET /health - Health check
- GET /info - Model information
- POST /predict - Make a prediction

## Example Prediction Request
```
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "age": 52,
       "sex": 1,
       "cp": 0,
       "trestbps": 125,
       "chol": 212,
       "fbs": 0,
       "restecg": 1,
       "thalach": 168,
       "exang": 0,
       "oldpeak": 1.0,
       "slope": 2,
       "ca": 2,
       "thal": 3
     }'
```
