import html

import joblib
import streamlit as st


st.set_page_config(
    page_title="NLP Sentiment Analysis",
    page_icon="💬",
    layout="centered",
)


@st.cache_resource
def load_resources():
    return {
        "svm": joblib.load("models/final_svm_model.pkl"),
        "naive_bayes": joblib.load("models/final_naive_bayes_model.pkl"),
        "logistic": joblib.load("models/sentiment_logistic_model.pkl"),
        "tfidf": joblib.load("models/tfidf_vectorizer.pkl"),
        "tfidf_improved": joblib.load(
            "models/sentiment_tfidf_vectorizer.pkl"
        ),
    }


resources = load_resources()

st.markdown(
    """
    <style>
        :root {
            --ink: #172033;
            --muted: #667085;
            --line: #d9dee8;
            --surface: #ffffff;
            --canvas: #f4f6f8;
            --accent: #176b5b;
            --accent-dark: #105145;
        }

        .stApp {
            background:
                linear-gradient(180deg, #edf5f2 0, #f4f6f8 280px);
            color: var(--ink);
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        [data-testid="stMainBlockContainer"] {
            max-width: 850px;
            padding-top: 4.5rem;
            padding-bottom: 5rem;
        }

        .hero {
            margin-bottom: 2rem;
        }

        .eyebrow {
            color: var(--accent);
            font-size: 0.76rem;
            font-weight: 750;
            letter-spacing: 0.08em;
            margin-bottom: 0.65rem;
            text-transform: uppercase;
        }

        .hero h1 {
            color: var(--ink);
            font-size: clamp(2.15rem, 7vw, 3.45rem);
            font-weight: 760;
            letter-spacing: 0;
            line-height: 1.04;
            margin: 0;
        }

        .hero p {
            color: var(--muted);
            font-size: 1.05rem;
            line-height: 1.65;
            margin: 1rem 0 0;
            max-width: 650px;
        }

        .model-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 1.25rem;
        }

        .model-chip {
            background: rgba(255, 255, 255, 0.72);
            border: 1px solid rgba(23, 107, 91, 0.18);
            border-radius: 999px;
            color: #31564f;
            font-size: 0.78rem;
            font-weight: 650;
            padding: 0.38rem 0.68rem;
        }

        [data-testid="stForm"] {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 8px;
            box-shadow: 0 12px 32px rgba(23, 32, 51, 0.07);
            padding: 1.35rem 1.35rem 1.15rem;
        }

        [data-testid="stForm"] label p {
            color: var(--ink);
            font-size: 0.92rem;
            font-weight: 700;
        }

        [data-testid="stTextArea"] textarea {
            background: #f8fafb;
            border: 1px solid #cfd6df;
            border-radius: 6px;
            color: var(--ink);
            font-size: 1rem;
            line-height: 1.55;
            min-height: 180px;
            padding: 1rem;
        }

        [data-testid="stTextArea"] textarea:focus {
            border-color: var(--accent);
            box-shadow: 0 0 0 3px rgba(23, 107, 91, 0.12);
        }

        .stButton > button,
        [data-testid="stFormSubmitButton"] > button {
            background: var(--accent);
            border: 1px solid var(--accent);
            border-radius: 6px;
            color: #ffffff;
            font-size: 0.96rem;
            font-weight: 700;
            min-height: 3rem;
            width: 100%;
        }

        .stButton > button:hover,
        [data-testid="stFormSubmitButton"] > button:hover {
            background: var(--accent-dark);
            border-color: var(--accent-dark);
            color: #ffffff;
        }

        .result {
            border: 1px solid;
            border-radius: 8px;
            margin-top: 1.5rem;
            padding: 1.4rem;
        }

        .result-positive {
            background: #edf8f2;
            border-color: #9dd7b9;
            color: #155b38;
        }

        .result-negative {
            background: #fff1f0;
            border-color: #efb2ad;
            color: #8c2922;
        }

        .result-neutral {
            background: #fff8e7;
            border-color: #e5cb83;
            color: #765615;
        }

        .result-label {
            font-size: 0.74rem;
            font-weight: 750;
            letter-spacing: 0.08em;
            opacity: 0.8;
            text-transform: uppercase;
        }

        .result-value {
            font-size: 1.8rem;
            font-weight: 780;
            letter-spacing: 0;
            line-height: 1.2;
            margin-top: 0.3rem;
        }

        [data-testid="stMetric"] {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 8px;
            min-height: 108px;
            padding: 0.9rem 1rem;
        }

        [data-testid="stMetricLabel"] {
            color: var(--muted);
        }

        [data-testid="stMetricValue"] {
            color: var(--ink);
            font-size: 1.15rem;
        }

        .footer {
            backdrop-filter: blur(10px);
            background: rgba(244, 246, 248, 0.92);
            border-top: 1px solid var(--line);
            bottom: 0;
            color: var(--muted);
            font-size: 0.82rem;
            left: 0;
            padding: 0.85rem 1rem;
            position: fixed;
            right: 0;
            text-align: center;
            z-index: 999;
        }

        @media (max-width: 640px) {
            [data-testid="stMainBlockContainer"] {
                padding: 2.5rem 1rem 5rem;
            }

            .hero {
                margin-bottom: 1.4rem;
            }

            [data-testid="stForm"] {
                padding: 1rem;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="hero">
        <div class="eyebrow">Team 5 · Machine Learning Project</div>
        <h1>NLP Sentiment Analysis</h1>
        <p>
            Enter a customer review to classify its tone as positive,
            negative, or neutral using a three-model voting ensemble.
        </p>
        <div class="model-strip">
            <span class="model-chip">Support Vector Machine</span>
            <span class="model-chip">Logistic Regression</span>
            <span class="model-chip">Naive Bayes</span>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)

example_reviews = {
    "Good phone with excellent battery life.": (
        "This is a good phone. The battery life is excellent and the "
        "performance is very good."
    ),
    "Perfect mobile for this price.": (
        "This is a perfect mobile for this price. The speed is good and "
        "the display looks excellent."
    ),
    "Good camera and amazing performance.": (
        "The camera quality is good, the performance is amazing, and the "
        "battery backup is excellent."
    ),
    "Bad phone with poor camera quality.": (
        "This is a bad phone. The camera quality is poor and the display "
        "is disappointing."
    ),
    "Worst mobile with very bad performance.": (
        "This is the worst mobile I have used. The performance is very bad "
        "and the phone is too slow."
    ),
    "Bad battery and terrible display.": (
        "The battery backup is bad, the display quality is terrible, and "
        "the phone is not worth buying."
    ),
    "Average phone with a good battery.": (
        "This is an average phone. The battery is good, but the camera "
        "quality is bad."
    ),
    "Camera is okay but performance is average.": (
        "The camera is okay and the performance is average. The phone is "
        "neither very good nor very bad."
    ),
    "Good display but bad sound quality.": (
        "The display is good, but the sound quality is bad. Overall, this "
        "is an average mobile."
    ),
}


def select_example():
    selected = st.session_state.selected_example
    if selected:
        st.session_state.review_text = example_reviews[selected]


st.selectbox(
    "Choose a sample review",
    options=list(example_reviews),
    index=None,
    placeholder="Select an example...",
    key="selected_example",
    on_change=select_example,
)

with st.form("sentiment_form"):
    review = st.text_area(
        "Customer review",
        placeholder=(
            "Example: The product arrived early and works exactly as expected."
        ),
        height=180,
        key="review_text",
    )
    submitted = st.form_submit_button(
        "Analyze sentiment",
        use_container_width=True,
    )

if submitted:
    if not review.strip():
        st.warning("Enter a review before running the analysis.")
    else:
        standard_input = resources["tfidf"].transform([review])
        improved_input = resources["tfidf_improved"].transform([review])

        svm_prediction = resources["svm"].predict(standard_input)[0]
        nb_prediction = resources["naive_bayes"].predict(standard_input)[0]
        logistic_prediction = resources["logistic"].predict(
            improved_input
        )[0]

        if svm_prediction in (logistic_prediction, nb_prediction):
            final_prediction = svm_prediction
        elif logistic_prediction == nb_prediction:
            final_prediction = logistic_prediction
        else:
            final_prediction = svm_prediction

        sentiment = str(final_prediction).strip().lower()
        sentiment_styles = {
            "positive": ("positive", "Positive", "😊"),
            "negative": ("negative", "Negative", "😞"),
            "neutral": ("neutral", "Neutral", "😐"),
        }
        style, label, emoji = sentiment_styles.get(
            sentiment,
            ("neutral", html.escape(str(final_prediction).title()), "💬"),
        )

        st.markdown(
            f"""
            <div class="result result-{style}">
                <div class="result-label">Ensemble result</div>
                <div class="result-value">{emoji} {label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Model breakdown")
        svm_column, logistic_column, nb_column = st.columns(3)
        with svm_column:
            st.metric("SVM", str(svm_prediction).title())
        with logistic_column:
            st.metric(
                "Logistic Regression",
                str(logistic_prediction).title(),
            )
        with nb_column:
            st.metric("Naive Bayes", str(nb_prediction).title())

        with st.expander("How the final result is selected"):
            st.write(
                "The models vote on the sentiment. A matching pair wins; "
                "if all three disagree, the SVM prediction is used as the "
                "tie-breaker."
            )

st.markdown(
    '<div class="footer">Built with love ❤️ by <strong>TEAM 5</strong></div>',
    unsafe_allow_html=True,
)
