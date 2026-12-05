# Fabric GSM vs. Strength Estimator

A simple Streamlit machine-learning app that estimates fabric strength from:

- Fabric GSM (g/m²)
- Yarn count (Ne)

The app uses **scikit-learn Linear Regression** and creates a reproducible
synthetic sample CSV automatically.

> **Important:** This is an educational demonstration. The generated data is
> artificial, and the output is not a real laboratory measurement or a
> production-quality prediction. Use real tested fabric data for practical work.

## Project files

- `app.py` — Streamlit application and model
- `requirements.txt` — Python libraries required to run the app

## Run on your computer

1. Install Python.
2. Open a terminal in this project folder.
3. Install the libraries:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the app:

   ```bash
   streamlit run app.py
   ```

5. Streamlit will show a local URL. Open it in your browser.

## Upload to GitHub

1. Create a new repository on GitHub.
2. Upload `app.py`, `requirements.txt`, and `readme.md`.
3. Make sure the dependency file is named **exactly** `requirements.txt`
   (with an **s**). Streamlit Community Cloud looks for this filename.

## Deploy on Streamlit Community Cloud

1. Open https://share.streamlit.io/ and sign in with GitHub.
2. Select **Create app**.
3. Choose your repository and branch.
4. Set the main file path to `app.py`.
5. Select **Deploy**.

After deployment, Streamlit will provide a shareable app URL.

## How it works

1. The app generates a sample dataset with GSM, yarn count, and synthetic strength.
2. It trains a multiple linear regression model.
3. You enter GSM and yarn count.
4. The model estimates strength and displays basic model evaluation metrics.
5. You can preview and download the generated CSV.

## Improving the model

For realistic results, prepare a CSV containing actual laboratory test results.
Use consistent units and test methods, then train and evaluate the model using
that real dataset.
