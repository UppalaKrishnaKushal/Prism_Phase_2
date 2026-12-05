# PRISM — Explainable FinTech & Credit Intelligence

Pure forward scenario engine combining 12 XBRL financial ratios, `ProsusAI/finbert` narrative embeddings (50-D PCA), cross-modal interaction signals, TreeSHAP attributions, and RBI-aligned Three-Gate credit underwriting.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy Free on Streamlit Community Cloud
1. Push this repository to GitHub (`.gitignore` automatically excludes `PRISM_Phase2.zip`, raw datasets/embeddings, and unused model variants).
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **Create app**.
3. Select your GitHub repository, branch (`main`), and main file path `app.py`.
4. Under **Advanced settings**, choose **Python 3.11** and click **Deploy**.
