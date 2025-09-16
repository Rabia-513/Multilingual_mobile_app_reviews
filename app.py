import streamlit as st
import pandas as pd
import re
import nltk
import matplotlib.pyplot as plt # Added for visualizations
from wordcloud import WordCloud # Added for word clouds
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from deep_translator import GoogleTranslator
from umap import UMAP
from hdbscan import HDBSCAN

# Cache resources to avoid reloading on every interaction
@st.cache_resource
def load_resources():
    nltk.download('stopwords', quiet=True)
    nltk.download('vader_lexicon', quiet=True)
    stop_words = set(stopwords.words('english'))

    # Initialize GoogleTranslator instance for translation
    translator_instance = GoogleTranslator(source='auto', target='en')

    embedding_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    # Initialize UMAP and HDBSCAN with desired parameters
    umap_model = UMAP(n_neighbors=2, n_components=5, metric='cosine', random_state=42)
    hdbscan_model = HDBSCAN(min_cluster_size=2, metric='euclidean', cluster_selection_method='eom', prediction_data=True)

    topic_model_instance = BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model
    )

    # Dummy fit BERTopic here once to avoid fitting on every user input later
    dummy_reviews_for_fit = [
        "This app is great, very useful features and easy to use.",
        "I found a bug, the app crashes frequently, please fix it soon.",
        "Neutral feedback, it works as expected.",
        "Customer support is excellent, they helped me quickly.",
        "The latest update introduced many problems, very disappointed.",
        "Love the new design, it's very intuitive and modern.",
        "The performance is slow, needs optimization.",
        "Great user interface, very clean and modern.",
        "I like the new features, but some bugs need fixing.",
        "Could be better, but it's okay for now."
    ]
    topic_model_instance.fit(dummy_reviews_for_fit)

    sid_instance = SentimentIntensityAnalyzer()

    tokenizer_instance = AutoTokenizer.from_pretrained("google/flan-t5-base")
    model_instance = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

    # Load the full cleaned dataset here for overall visualizations
    try:
        df_full_dataset = pd.read_csv("multilingual_app_reviews_cleaned.csv")
        df_full_dataset.dropna(subset=['review_text', 'cleaned_review'], inplace=True) # Ensure both columns exist and are clean
        # Recalculate sentiment for the full dataset if not already present or to ensure consistency
        df_full_dataset['sentiment'] = df_full_dataset['cleaned_review'].apply(
            lambda x: 'positive' if sid_instance.polarity_scores(x)['compound'] >= 0.05 else
                      ('negative' if sid_instance.polarity_scores(x)['compound'] <= -0.05 else 'neutral')
        )
    except FileNotFoundError:
        st.error("Error: 'multilingual_app_reviews_cleaned.csv' not found. Please run the batch processing script first.")
        st.stop() # Stop the app if the file is missing

    return translator_instance, topic_model_instance, sid_instance, tokenizer_instance, model_instance, stop_words, df_full_dataset

# Load all resources including the full dataset
translator, topic_model, sid, tokenizer, model, stop_words, df_full_dataset = load_resources()

# Streamlit App UI
st.title("Customer Review Analyzer")
st.write("Input a customer review in any language and get an AI-generated response.")

user_review = st.text_area("Enter a review here:", height=150)

if st.button("Analyze Review"):
    if user_review:
        st.write("---")
        with st.spinner("Detecting language and translating..."):
            try:
                # Correct usage for deep_translator: Call detect on the class, translate on the instance
                detected_lang = GoogleTranslator.detect(user_review) # FIXED: Call detect on the class
                translated_review = translator.translate(user_review) # Call translate on the instance

                st.info(f"Detected Language: **{detected_lang}**")
                st.markdown(f"**Translated Review:** {translated_review}")
            except Exception as e:
                st.error(f"Translation failed: {e}. Please ensure the input is valid text.")
                translated_review = user_review # Fallback to original if translation fails

        cleaned_review = translated_review.lower()
        cleaned_review = re.sub(r'[^a-zA-Z\s]', '', cleaned_review)
        words = cleaned_review.split()
        cleaned_review = " ".join([word for word in words if word not in stop_words])

        with st.spinner("Analyzing topic..."):
            if cleaned_review:
                topic_id, _ = topic_model.transform([cleaned_review])
                st.success(f"**Detected Topic ID:** {topic_id[0]}")
            else:
                st.warning("Review is too short or became empty after cleaning. Cannot detect topic.")
                topic_id = [-1]

        with st.spinner("Analyzing sentiment..."):
            sentiment_score = sid.polarity_scores(cleaned_review)['compound']
            if sentiment_score >= 0.05:
                sentiment = 'positive'
            elif sentiment_score <= -0.05:
                sentiment = 'negative'
            else:
                sentiment = 'neutral'
            st.success(f"**Sentiment:** {sentiment}")

        with st.spinner("Generating response..."):
            prompt = f"""
            You are a helpful and professional customer support agent for a mobile app.
            A customer has left a {sentiment} review about topic #{topic_id[0]}.
            Here is what they said: "{translated_review}"

            As a customer support agent, draft a polite and empathetic response to this review.
            The response should be 1-2 sentences and not repetitive.
            """
            inputs = tokenizer(prompt.strip(), return_tensors="pt", truncation=True, max_length=512)
            outputs = model.generate(**inputs, max_new_tokens=80, num_beams=5, early_stopping=True)
            auto_response = tokenizer.decode(outputs[0], skip_special_tokens=True)

        st.subheader("Auto-generated Response")
        response_text = st.text_area("Response", value=auto_response, height=100)

        st.code(response_text, language='text')
        st.button("Copy to Clipboard (Manual)", on_click=lambda: st.write("Please manually copy the text above."))

    else:
        st.warning("Please enter a review to analyze.")

# --- Overall Dataset Visualizations ---
st.subheader("Overall Dataset Insights")

# Pie chart: Sentiment distribution (Overall Dataset)
st.write("### Sentiment Distribution (Overall Dataset)")
sentiment_counts = df_full_dataset['sentiment'].value_counts()
fig_pie, ax_pie = plt.subplots()
sentiment_counts.plot.pie(autopct='%1.1f%%', ax=ax_pie)
ax_pie.set_ylabel("")
st.pyplot(fig_pie)

# Word cloud for NEGATIVE reviews (Overall Dataset)
st.write("### Word Cloud for Negative Reviews (Overall Dataset)")
negative_text = " ".join(df_full_dataset[df_full_dataset['sentiment'] == 'negative']['cleaned_review'])
wordcloud_neg = WordCloud(width=800, height=400, background_color='white', stopwords=stop_words).generate(negative_text)
fig_neg, ax_neg = plt.subplots()
ax_neg.imshow(wordcloud_neg, interpolation='bilinear')
ax_neg.axis("off")
st.pyplot(fig_neg)

# Word cloud for POSITIVE reviews (Overall Dataset)
st.write("### Word Cloud for Positive Reviews (Overall Dataset)")
positive_text = " ".join(df_full_dataset[df_full_dataset['sentiment'] == 'positive']['cleaned_review'])
wordcloud_pos = WordCloud(width=800, height=400, background_color='white', stopwords=stop_words).generate(positive_text)
fig_pos, ax_pos = plt.subplots()
ax_pos.imshow(wordcloud_pos, interpolation='bilinear')
ax_pos.axis("off")
st.pyplot(fig_pos)
