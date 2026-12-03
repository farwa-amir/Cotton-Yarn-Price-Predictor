# Cotton Yarn Price Predictor (25TE074)

**Course:** AI234 – Artificial Intelligence  
**Department:** Textile Engineering, MUET Jamshoro  
**Assigned topic:** Cotton Yarn Price Predictor (Simple ML)

## Project overview
This Streamlit web application uses a simple Linear Regression model to estimate an illustrative cotton yarn price (PKR/kg) from a cotton raw-material rate (PKR/kg).

## Files
- `app.py` – Streamlit application and ML model
- `cotton_yarn_sample.csv` – AI-generated illustrative sample data
- `requirements.txt` – Python dependencies

## Run locally
1. Install Python.
2. Open a terminal in this project folder.
3. Install dependencies: `pip install -r requirements.txt`
4. Run: `streamlit run app.py`

## Dataset note
The CSV contains synthetic/AI-generated educational sample values. It is not verified market or mill data and must not be represented as actual current prices.

## Responsible use and limitations
The model uses only cotton rate as an input. Real yarn prices also depend on yarn count, fiber quality, waste, spinning conversion cost, energy, labor, demand and market conditions. Predictions are estimates, may be biased by the sample data, and should not be used alone for commercial decisions. Do not upload confidential company data.

## Deployment
Upload all three project files to a **public GitHub repository**, then deploy `app.py` through Streamlit Community Cloud.
