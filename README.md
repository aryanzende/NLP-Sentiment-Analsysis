# NLP Sentiment Analysis App

A Streamlit web application that predicts whether text expresses Positive,
Negative, or Neutral sentiment.

The app uses trained Support Vector Machine (SVM), Logistic Regression, and
Naive Bayes models. Their predictions are combined with a voting ensemble,
using the SVM prediction as the tie-breaker.

## Project Structure

```text
NLP_SENTIMENT_ANALYSIS/
|-- app.py
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- models/
|   |-- final_svm_model.pkl
|   |-- final_naive_bayes_model.pkl
|   |-- sentiment_logistic_model.pkl
|   |-- sentiment_tfidf_vectorizer.pkl
|   `-- tfidf_vectorizer.pkl
|-- notebooks/
|   `-- NLP_Sentiment_Analysis.ipynb
`-- data/
    `-- .gitkeep
```

## Local Setup

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Cloud Deployment

Create a Streamlit Community Cloud app from this GitHub repository and set the
main file path to:

```text
app.py
```

The datasets in `data/` are excluded from Git. The trained model files in
`models/` must remain in the repository for the deployed app to run.

Built with love ❤️ by TEAM 5
