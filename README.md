# Email Spam Classifier ML

A Streamlit app that classifies emails as **Spam** or **Ham** using an ensemble (VotingClassifier) trained on the SMS Spam Collection dataset.

## Models

Trained and serialized in `Untitled-1.ipynb`:

- Logistic Regression
- Multinomial Naive Bayes
- Random Forest
- Extra Trees
- XGBoost
- Voting Classifier (used by the app)
- Stacking Classifier

## Running the app

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install streamlit scikit-learn xgboost nltk numpy pandas
streamlit run app.py
```

The first run will download the required NLTK corpora (`punkt`, `stopwords`).

## Files

- `app.py` — Streamlit UI
- `Untitled-1.ipynb` — training notebook
- `spam.csv` — dataset (Git LFS)
- `*.pkl` — vectorizer and model artifacts (Git LFS)

## Note on large files

Model artifacts and the dataset are stored via Git LFS. After cloning:

```bash
git lfs install
git lfs pull
```
