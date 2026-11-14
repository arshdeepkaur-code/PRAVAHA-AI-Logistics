# PRAVAHA — AI Logistics & Accessibility Intelligence Prototype

## What is included
- `index.html` — light professional PRAVAHA dashboard with Leaflet map, route visualization, analytics and incident UI.
- `backend/main.py` — FastAPI backend that loads the supplied XGBoost `model.pkl` and `label_encoder.pkl` and exposes risk + route optimization APIs.
- `backend/model.pkl` — your trained XGBoost model.
- `backend/label_encoder.pkl` — your supplied LabelEncoder.
- `data/final_merged_training_data.csv` — supplied road training data used for nearest-road feature lookup.
- `data/dataset6_vehicle_tracking_REAL.csv` — Vehicle tracking dataset.
- `data/real_locations_combined.csv` — Location dataset.
- `requirements.txt` — Python dependencies.

## Run in VS Code (Windows)
1. Open this folder in VS Code.
2. Open Terminal in VS Code.
3. Create and activate a virtual environment:
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks activation, use Command Prompt terminal:
   ```cmd
   .venv\Scripts\activate.bat
   ```
4. Install dependencies:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
5. Start the backend:
   ```powershell
   uvicorn backend.main:app --reload
   ```
6. Open `index.html` with VS Code Live Server. The backend must remain running at `http://127.0.0.1:8000`.

## Important
- The route geometry uses OSRM when internet is available. If routing is unavailable, the backend uses a clearly labeled demo fallback geometry so the pitch does not break.
- The XGBoost model is real and is loaded from `backend/model.pkl`. The model expects: `slope_proxy`, `condition_score`, `avg_rainfall`, `road_type_encoded`.
- This is a prototype decision-support system. Do not describe the demo data or routing fallback as live government data.
