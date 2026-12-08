# Banknote Authentication

A small Streamlit app that trains a scaled 3-neighbor KNN classifier from `data_banknote_authentication.csv` and lets you try feature values interactively. This is a learning demo, not a real banknote verification tool.

## Run locally

Keep `app.py`, `requirements.txt`, and `data_banknote_authentication.csv` together in this folder. Then run:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, and `data_banknote_authentication.csv` to a GitHub repository.
2. In Streamlit Community Cloud, create a new app and choose that repository and branch.
3. Set the main file path to `app.py`, then deploy.

The CSV is required at startup, so include it in the repository. The app reports held-out accuracy for a stratified 80/20 split. Labels follow the dataset convention: 0 = genuine, 1 = forged.
