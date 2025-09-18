import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics
import lime
import lime.lime_text
from sklearn.pipeline import make_pipeline

# -----------------------------
# Load Dataset
# -----------------------------
@st.cache_resource
def load_dataset():
    df = pd.read_csv("SMSSpamCollection", sep="\t", names=["label", "message"])
    df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})
    return df

df = load_dataset()

# -----------------------------
# Train Models
# -----------------------------
@st.cache_resource
def train_models():
    X_train, X_test, y_train, y_test = train_test_split(
        df['message'], df['label_num'], test_size=0.2, random_state=42
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=200),
        "Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    results = {}
    trained_models = {}

    for name, clf in models.items():
        vectorizer = TfidfVectorizer(stop_words="english")
        X_train_vec = vectorizer.fit_transform(X_train)
        X_test_vec = vectorizer.transform(X_test)
        clf.fit(X_train_vec, y_train)
        acc = metrics.accuracy_score(y_test, clf.predict(X_test_vec))
        results[name] = acc
        trained_models[name] = (clf, vectorizer)

    return trained_models, results

models, results = train_models()

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("📱 SMS Spam Detection App")
st.sidebar.header("🔧 Options")
choice = st.sidebar.radio("Choose Mode:", ["Dataset Insights", "Single Prediction", "Batch Prediction"])

selected_model_name = st.sidebar.selectbox("Select Model", list(models.keys()))
model, vectorizer = models[selected_model_name]

st.sidebar.success(f"Selected Model: {selected_model_name} (Acc: {results[selected_model_name]:.2f})")

# -----------------------------
# Mode 1: Dataset Insights
# -----------------------------
if choice == "Dataset Insights":
    st.header("📊 Dataset Insights")

    st.write("### Class Distribution")
    fig, ax = plt.subplots()
    sns.countplot(x="label", data=df, ax=ax)
    st.pyplot(fig)

    st.write("### WordCloud for Spam Messages")
    spam_words = " ".join(df[df['label']=="spam"]["message"])
    spam_wc = WordCloud(width=600, height=400, background_color="white").generate(spam_words)
    st.image(spam_wc.to_array())

    st.write("### Message Length Distribution")
    df['length'] = df['message'].apply(len)
    fig, ax = plt.subplots()
    sns.histplot(df, x='length', hue='label', bins=50, ax=ax, palette="Set2")
    st.pyplot(fig)

# -----------------------------
# Mode 2: Single Prediction
# -----------------------------
elif choice == "Single Prediction":
    st.header("✉️ Single Message Prediction")
    user_message = st.text_area("Enter an SMS message:")

    if st.button("Predict"):
        if user_message.strip() == "":
            st.warning("Please enter a message first!")
        else:
            vec = vectorizer.transform([user_message])
            prediction = model.predict(vec)[0]
            prediction_proba = model.predict_proba(vec)[0]

            # Main Prediction
            if prediction == 1:
                st.error(f"🚨 Spam detected! (Confidence: {prediction_proba[1]:.2f})")
                risk = "High" if prediction_proba[1] > 0.8 else "Medium"
                st.write(f"**Spam Risk Level:** {risk}")
            else:
                st.success(f"✅ Not Spam. (Confidence: {prediction_proba[0]:.2f})")
                risk = "Low"
                st.write(f"**Spam Risk Level:** {risk}")

            # Extra Analysis
            msg_len = len(user_message)
            st.write(f"**Message Length:** {msg_len} characters")

            spam_keywords = ["win", "winner", "free", "claim", "urgent", "prize", "cash"]
            found_keywords = [word for word in spam_keywords if word.lower() in user_message.lower()]
            if found_keywords:
                st.write(f"**Spam Keywords Detected:** {', '.join(found_keywords)}")
            else:
                st.write("**Spam Keywords Detected:** None")

            # Explainability with LIME
            st.subheader("🔎 Explanation (LIME)")
            lime_explainer = lime.lime_text.LimeTextExplainer(class_names=["Ham", "Spam"])
            pipeline = make_pipeline(vectorizer, model)
            exp = lime_explainer.explain_instance(user_message, pipeline.predict_proba, num_features=6)
            st.write(exp.as_list())

# -----------------------------
# Mode 3: Batch Prediction
# -----------------------------
elif choice == "Batch Prediction":
    st.header("📂 Batch Prediction from CSV")
    st.write("Upload a CSV file with a column named `message`.")

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file:
        batch_df = pd.read_csv(uploaded_file)
        if "message" not in batch_df.columns:
            st.error("CSV must have a column named 'message'.")
        else:
            vecs = vectorizer.transform(batch_df['message'])
            preds = model.predict(vecs)
            probs = model.predict_proba(vecs)[:,1]
            batch_df['Prediction'] = ["Spam" if p == 1 else "Ham" for p in preds]
            batch_df['Confidence'] = probs

            st.write("### 🔎 Sample Predictions")
            st.write(batch_df.head(10))

            # Summary
            spam_count = (batch_df['Prediction'] == "Spam").sum()
            ham_count = (batch_df['Prediction'] == "Ham").sum()
            st.write(f"**Summary:** {spam_count} Spam, {ham_count} Ham")

            fig, ax = plt.subplots()
            sns.countplot(x="Prediction", data=batch_df, ax=ax, palette="Set1")
            st.pyplot(fig)

            st.download_button(
                "Download Predictions",
                batch_df.to_csv(index=False).encode("utf-8"),
                file_name="predictions.csv",
                mime="text/csv"
            )
