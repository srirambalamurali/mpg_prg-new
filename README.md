# Auto MPG AI Studio

A production-style full-stack AI web application for predicting vehicle fuel efficiency with a FastAPI backend and a modern responsive frontend.

## What it does

- Predicts estimated MPG from vehicle characteristics
- Exposes a FastAPI prediction endpoint backed by a saved scikit-learn pipeline
- Presents the model inside a glassmorphism dashboard UI with motion, loading states, validation, and result insights
- Serves the frontend and API from the same backend for a simple production deployment path

## Tech Stack

- Frontend: HTML, CSS, JavaScript
- Backend: FastAPI
- ML: scikit-learn pipeline loaded from `backend/model/final_pipeline.pkl`
- Data: Auto MPG dataset stored in `backend/model/auto-mpg.csv`

## Project Structure

```text
project-root/
├── backend/
│   ├── main.py
│   ├── model/
│   ├── routes/
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── css/
│   ├── js/
│   └── assets/
└── README.md
```

## Running Locally

1. Create and activate a Python 3.11 environment.
2. Install dependencies from `backend/requirements.txt`.
3. Start the app from the project root:

```bash
uvicorn backend.main:app --reload
```

4. Open `http://127.0.0.1:8000` in your browser.

## API

### `GET /api/health`
Returns a simple service health payload.

### `POST /api/predict`
Accepts a JSON body like this:

```json
{
  "car_name": "toyota corolla",
  "cylinders": 4,
  "displacement": 120,
  "horsepower": 90,
  "weight": 2500,
  "acceleration": 15,
  "model_year": 76,
  "origin": 2
}
```

## Notes

- The backend derives the model's brand one-hot features from `car_name`.
- `origin` is encoded internally for the saved pipeline.
- The confidence meter is a heuristic confidence score based on how typical the numeric inputs are relative to the training data.
- The UI is intentionally designed as a SaaS-style dashboard rather than a notebook demo.
