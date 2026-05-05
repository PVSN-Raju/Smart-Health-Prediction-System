# Smart Health Prediction System

A multi-disease machine learning web application built with Python, Flask, scikit-learn, and SQLite.

## Resume-Ready Highlights

- Built a multi-model health prediction platform for diabetes, heart disease, chronic kidney disease, and liver disease
- Designed separate training pipelines for disease-specific datasets and feature schemas
- Added responsive Flask UI, REST API endpoints, local SQLite prediction history, and Docker-based deployment support
- Integrated structured preprocessing for mixed numeric and categorical medical inputs

## Current Features

- 4 disease prediction modules
- Separate saved models for each disease
- Responsive dashboard-style frontend
- HTML form predictions
- JSON API predictions
- SQLite prediction history
- Dockerfile for container deployment
- Gunicorn-ready production startup

## Tech Stack

- `Python`
- `Flask`
- `pandas`
- `scikit-learn`
- `joblib`
- `SQLite`
- `HTML/CSS`
- `Gunicorn`
- `Docker`

## Project Structure

```text
.
|-- app.py
|-- train_model.py
|-- train_heart_model.py
|-- train_kidney_model.py
|-- train_liver_model.py
|-- requirements.txt
|-- Dockerfile
|-- README.md
|-- data/
|-- instance/
|-- model/
|-- static/
|   `-- css/
|       `-- style.css
`-- templates/
    |-- disease_form.html
    |-- history.html
    `-- index.html
```

## What Each Part Does

- `app.py`: Flask app, browser routes, API routes, and SQLite history storage
- `train_model.py`: diabetes model training
- `train_heart_model.py`: heart disease model training
- `train_kidney_model.py`: kidney disease model training
- `train_liver_model.py`: liver disease model training
- `model/`: trained `.pkl` model files
- `data/`: raw datasets
- `instance/predictions.db`: local SQLite database for prediction history

## Local Setup

1. Create and activate a virtual environment
2. Install requirements
3. Place datasets in `data/`
4. Train the models
5. Start Flask

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train_model.py
python train_heart_model.py
python train_kidney_model.py
python train_liver_model.py
python app.py
```

Open:

[http://127.0.0.1:5000](http://127.0.0.1:5000)

## API Endpoints

### Health Check

```http
GET /api/health
```

### Recent Predictions

```http
GET /api/predictions/recent
```

### Disease Prediction

```http
POST /api/predict/<disease_key>
Content-Type: application/json
```

Supported `disease_key` values:

- `diabetes`
- `heart`
- `kidney`
- `liver`

### Example Request

```json
{
  "pregnancies": 2,
  "glucose": 120,
  "blood_pressure": 70,
  "skin_thickness": 20,
  "insulin": 79,
  "bmi": 28.2,
  "diabetes_pedigree": 0.35,
  "age": 33
}
```

## Prediction History

Every successful prediction is stored in SQLite with:

- disease name
- input snapshot
- model output
- probability
- timestamp

This makes the project feel much closer to a real deployable application.

## Docker

Build the container:

```bash
docker build -t smart-health-prediction .
```

Run it:

```bash
docker run -p 5000:5000 smart-health-prediction
```

## Deployment Notes

- `gunicorn` is already included for production serving
- the app now binds to `0.0.0.0`
- Docker support is included
- local prediction history uses SQLite

Important:
- if you deploy from GitHub, make sure trained model files are available in the deployment environment
- currently `model/*.pkl` is ignored in git, so either train during deployment or intentionally include model artifacts for your hosting strategy

## Strong Next Steps

If you want to take this further:

- add authentication and user accounts
- move from SQLite to PostgreSQL
- add model explainability with SHAP
- add charts and analytics
- add unit/integration tests
- add CI/CD with GitHub Actions

## Important Note

This project is for educational and portfolio use. It should not be treated as a real medical diagnosis system.
