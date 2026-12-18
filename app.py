import streamlit as st
import joblib
import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="TruthLens - Fake News Detection",
    page_icon="📰",
    layout="wide"
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():
    model = joblib.load("svm_fake_news_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer


model, vectorizer = load_model()


# ============================================================
# MODEL INFORMATION
# ============================================================

DATASET_ARTICLES = 77804
TRAINING_SAMPLES = 62243
TESTING_SAMPLES = 15561

ACCURACY = 97.46
PRECISION = 97.00
RECALL = 97.00
F1_SCORE = 97.00


# Actual confusion matrix from your latest training
CONFUSION_MATRIX = np.array([
    [7463, 244],
    [152, 7702]
])


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    /* Main page */

    .stApp {
        background: #07111f;
        color: #f8fafc;
    }


    /* Page width */

    .block-container {
        max-width: 1250px;
        padding-top: 35px;
        padding-bottom: 50px;
    }


    /* Hide Streamlit menu/footer */

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }


    /* Main title */

    .main-title {
        font-size: 40px;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 5px;
    }

    .main-title span {
        color: #38bdf8;
    }


    /* Subtitle */

    .subtitle {
        color: #94a3b8;
        font-size: 15px;
        margin-bottom: 8px;
    }


    /* Online status */

    .online-status {
        color: #4ade80;
        font-size: 13px;
        font-weight: 700;
        margin-bottom: 30px;
    }


    /* Section heading */

    .section-heading {
        font-size: 24px;
        font-weight: 750;
        color: #f8fafc;
        margin-top: 25px;
        margin-bottom: 5px;
    }


    /* Section description */

    .section-description {
        color: #94a3b8;
        font-size: 14px;
        margin-bottom: 15px;
    }


    /* Text area */

    textarea {
        background-color: #0f1b2d !important;
        color: #f8fafc !important;
        border: 1px solid #263750 !important;
        border-radius: 12px !important;
    }


    /* Analyze button */

    .stButton > button {
        width: 100%;
        height: 48px;
        border-radius: 10px;
        border: none;
        color: white;
        font-size: 16px;
        font-weight: 700;
        background: linear-gradient(
            90deg,
            #2563eb,
            #7c3aed
        );
    }


    .stButton > button:hover {
        background: linear-gradient(
            90deg,
            #1d4ed8,
            #6d28d9
        );
    }


    /* Metric cards */

    [data-testid="stMetric"] {
        background-color: #0f1b2d;
        border: 1px solid #263750;
        border-radius: 12px;
        padding: 15px;
        min-height: 105px;
    }


    [data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
    }


    [data-testid="stMetricValue"] {
        color: #f8fafc !important;
    }


    /* Expander */

    [data-testid="stExpander"] {
        background-color: #0f1b2d;
        border: 1px solid #263750;
        border-radius: 12px;
    }


    /* Footer */

    .footer {
        text-align: center;
        color: #64748b;
        font-size: 12px;
        margin-top: 40px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">📰 Truth<span>Lens</span></div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent Fake News Detection using Natural Language Processing'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="online-status">● AI MODEL ONLINE</div>',
    unsafe_allow_html=True
)


# ============================================================
# ANALYZE NEWS ARTICLE
# ============================================================

st.markdown(
    '<div class="section-heading">🔍 Analyze a News Article</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Paste a complete news article below and let the NLP model analyze it.'
    '</div>',
    unsafe_allow_html=True
)


news_text = st.text_area(
    "News Article",
    height=220,
    placeholder="Paste the complete news article here...",
    label_visibility="collapsed"
)


analyze = st.button("🔍 Analyze Article")


# ============================================================
# PREDICTION
# ============================================================

if analyze:

    if not news_text.strip():

        st.warning(
            "⚠️ Please enter a news article before analyzing."
        )

    else:

        word_count = len(news_text.split())


        # ----------------------------------------------------
        # SHORT TEXT
        # ----------------------------------------------------

        if word_count < 10:

            st.warning("⚠️ Short Text Detected")

            st.info(
                "This text is too short for reliable news "
                "classification. Please enter a longer news article."
            )

            st.write(
                f"Word count: **{word_count}**"
            )


        else:

            # ------------------------------------------------
            # TF-IDF
            # ------------------------------------------------

            news_vector = vectorizer.transform([news_text])


            # ------------------------------------------------
            # PREDICTION
            # ------------------------------------------------

            prediction = model.predict(news_vector)[0]


            # =================================================
            # RESULT
            # =================================================

            if prediction == 0:

                st.success("🟢 REAL NEWS")

                st.write(
                    "The model predicts that this news article "
                    "is likely **REAL**."
                )

            else:

                st.error("🔴 FAKE NEWS")

                st.write(
                    "The model predicts that this news article "
                    "is likely **FAKE**."
                )


            # =================================================
            # PREDICTION INFORMATION
            # =================================================

            st.markdown(
                '<div class="section-heading">'
                '🔎 Prediction Information'
                '</div>',
                unsafe_allow_html=True
            )


            prediction_col, word_col = st.columns(2)


            with prediction_col:

                if prediction == 0:

                    st.metric(
                        "Prediction",
                        "REAL"
                    )

                else:

                    st.metric(
                        "Prediction",
                        "FAKE"
                    )


            with word_col:

                st.metric(
                    "Article Word Count",
                    f"{word_count:,}"
                )


            # =================================================
            # MODEL PERFORMANCE
            # =================================================

            st.markdown(
                '<div class="section-heading">'
                '📊 Model Performance'
                '</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="section-description">'
                'Performance of the trained Support Vector Machine classifier.'
                '</div>',
                unsafe_allow_html=True
            )


            performance1, performance2, performance3, performance4 = st.columns(4)


            with performance1:

                st.metric(
                    "Accuracy",
                    "97.46%"
                )


            with performance2:

                st.metric(
                    "Precision",
                    "97.00%"
                )


            with performance3:

                st.metric(
                    "Recall",
                    "97.00%"
                )


            with performance4:

                st.metric(
                    "F1 Score",
                    "97.00%"
                )


            # =================================================
            # ANALYTICS
            # =================================================

            st.markdown(
                '<div class="section-heading">'
                '📈 Model Analytics'
                '</div>',
                unsafe_allow_html=True
            )


            # =================================================
            # THREE EQUAL CHART COLUMNS
            # =================================================

            chart_col1, chart_col2, chart_col3 = st.columns(
                3,
                gap="medium"
            )


            # =================================================
            # CHART 1 - DONUT
            # =================================================

            with chart_col1:

                st.markdown("### 🎯 Accuracy")


                fig1, ax1 = plt.subplots(
                    figsize=(4.2, 3.6)
                )


                accuracy_values = [
                    ACCURACY,
                    100 - ACCURACY
                ]


                ax1.pie(
                    accuracy_values,
                    startangle=90,
                    colors=[
                        "#22c55e",
                        "#1e293b"
                    ],
                    wedgeprops={
                        "width": 0.35,
                        "edgecolor": "#07111f"
                    }
                )


                ax1.text(
                    0,
                    0,
                    f"{ACCURACY}%",
                    ha="center",
                    va="center",
                    fontsize=20,
                    fontweight="bold",
                    color="white"
                )


                ax1.set_title(
                    "Overall Accuracy",
                    color="#cbd5e1",
                    fontsize=12,
                    pad=12
                )


                ax1.axis("equal")


                fig1.patch.set_facecolor("#0f1b2d")
                ax1.set_facecolor("#0f1b2d")


                st.pyplot(
                    fig1,
                    use_container_width=True
                )


                plt.close(fig1)


            # =================================================
            # CHART 2 - BAR CHART
            # =================================================

            with chart_col2:

                st.markdown("### 📊 Performance")


                names = [
                    "Precision",
                    "Recall",
                    "F1 Score"
                ]


                values = [
                    PRECISION,
                    RECALL,
                    F1_SCORE
                ]


                fig2, ax2 = plt.subplots(
                    figsize=(4.2, 3.6)
                )


                bars = ax2.bar(
                    names,
                    values,
                    width=0.55,
                    color=[
                        "#38bdf8",
                        "#a78bfa",
                        "#f59e0b"
                    ]
                )


                ax2.set_ylim(
                    0,
                    105
                )


                ax2.set_ylabel(
                    "Score (%)",
                    color="#cbd5e1"
                )


                ax2.set_title(
                    "Classification Metrics",
                    color="#cbd5e1",
                    fontsize=12,
                    pad=12
                )


                ax2.tick_params(
                    colors="#cbd5e1"
                )


                ax2.spines["top"].set_visible(False)
                ax2.spines["right"].set_visible(False)


                ax2.spines["left"].set_color(
                    "#334155"
                )

                ax2.spines["bottom"].set_color(
                    "#334155"
                )


                ax2.grid(
                    axis="y",
                    alpha=0.15
                )


                for bar, value in zip(
                    bars,
                    values
                ):

                    ax2.text(
                        bar.get_x()
                        + bar.get_width() / 2,
                        value + 2,
                        f"{value:.0f}%",
                        ha="center",
                        va="bottom",
                        color="white",
                        fontsize=10,
                        fontweight="bold"
                    )


                fig2.patch.set_facecolor("#0f1b2d")
                ax2.set_facecolor("#0f1b2d")


                st.pyplot(
                    fig2,
                    use_container_width=True
                )


                plt.close(fig2)


            # =================================================
            # CHART 3 - CONFUSION MATRIX
            # =================================================

            with chart_col3:

                st.markdown("### 🔲 Confusion Matrix")


                fig3, ax3 = plt.subplots(
                    figsize=(4.2, 3.6)
                )


                image = ax3.imshow(
                    CONFUSION_MATRIX,
                    cmap="Blues"
                )


                ax3.set_xticks(
                    [0, 1]
                )

                ax3.set_yticks(
                    [0, 1]
                )


                ax3.set_xticklabels(
                    ["REAL", "FAKE"],
                    color="#cbd5e1"
                )


                ax3.set_yticklabels(
                    ["REAL", "FAKE"],
                    color="#cbd5e1"
                )


                ax3.set_xlabel(
                    "Predicted",
                    color="#cbd5e1"
                )


                ax3.set_ylabel(
                    "Actual",
                    color="#cbd5e1"
                )


                ax3.set_title(
                    "Prediction Results",
                    color="#cbd5e1",
                    fontsize=12,
                    pad=12
                )


                for row in range(2):

                    for col in range(2):

                        ax3.text(
                            col,
                            row,
                            f"{CONFUSION_MATRIX[row, col]:,}",
                            ha="center",
                            va="center",
                            color="white",
                            fontsize=12,
                            fontweight="bold"
                        )


                ax3.tick_params(
                    colors="#cbd5e1"
                )


                fig3.patch.set_facecolor("#0f1b2d")
                ax3.set_facecolor("#0f1b2d")


                st.pyplot(
                    fig3,
                    use_container_width=True
                )


                plt.close(fig3)


# ============================================================
# DATASET & MODEL INFORMATION
# ============================================================

st.markdown(
    '<div class="section-heading">'
    '🗂️ Dataset & Model Information'
    '</div>',
    unsafe_allow_html=True
)


st.markdown(
    '<div class="section-description">'
    'Dataset and algorithm information used by TruthLens.'
    '</div>',
    unsafe_allow_html=True
)


info1, info2, info3, info4 = st.columns(4)


with info1:

    st.metric(
        "Dataset Articles",
        "77,804"
    )


with info2:

    st.metric(
        "Training Samples",
        "62,243"
    )


with info3:

    st.metric(
        "Testing Samples",
        "15,561"
    )


with info4:

    st.metric(
        "Algorithm",
        "SVM"
    )


# ============================================================
# HOW THE SYSTEM WORKS
# ============================================================

st.markdown(
    '<div class="section-heading">'
    '🤖 How the System Works'
    '</div>',
    unsafe_allow_html=True
)


with st.expander(
    "View NLP Classification Pipeline"
):

    st.write(
        "### 1️⃣ News Article Input"
    )

    st.write(
        "The user enters a news article."
    )


    st.write(
        "### 2️⃣ Text Processing"
    )

    st.write(
        "The article is prepared for NLP analysis."
    )


    st.write(
        "### 3️⃣ TF-IDF Feature Extraction"
    )

    st.write(
        "TF-IDF converts the article into numerical features."
    )


    st.write(
        "### 4️⃣ SVM Classification"
    )

    st.write(
        "The Support Vector Machine analyzes the extracted features."
    )


    st.write(
        "### 5️⃣ Prediction"
    )

    st.write(
        "The model predicts whether the article is REAL or FAKE."
    )


    st.write(
        "### 6️⃣ Result"
    )

    st.write(
        "The prediction and model performance are displayed."
    )


# ============================================================
# DISCLAIMER
# ============================================================

st.warning(
    "⚠️ TruthLens provides an AI-based prediction and should "
    "not be treated as a definitive fact-check. Always verify "
    "important information using reliable sources."
)


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        TruthLens • NLP-Based Fake News Detection System<br>
        TF-IDF • Support Vector Machine • Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
# Updated project using Git and GitHub