# Multilingual_mobile_app_reviews
Project Report:
                           Multilingual Sentiment-Aware Review Response Generator using Generative AI

1. Purpose of the Project
The primary goal of this project is to develop an automated system that can detect the sentiment of customer reviews, identify key topics within them, and then generate personalized, human-like responses using generative AI. This kind of system aims to mimic how companies handle customer support automation, providing quick and relevant feedback.
Real-World Applications for such a system are vast:
•	E-commerce platforms: Automatically responding to customer feedback on product pages.
•	Hotels/Airlines: Managing and replying to reviews across various travel platforms like TripAdvisor or Booking.com.
•	SaaS/Apps: Providing instant responses to app reviews on Google Play Store or Apple App Store.
•	Support Chatbots: Pre-training chatbots on review data to improve their conversational tone and relevance in customer interactions.

2. Implementation Steps
The project follows a structured approach, combining several Natural Language Processing (NLP) techniques and generative AI models.
2.1. Preprocessing (Multilingual Ready)
This initial phase prepares the raw review text for analysis.
•	Language Detection: Reviews, which can be in multiple languages, are first processed to determine their original language.
 

•	Translation to English: To enable consistent analysis with English-centric models, non-English reviews are translated into English. For this, the deep_translator library (specifically GoogleTranslator) is used, which handles automatic source language detection.
 
                        Fig 2:Translation of reviews

•	Text Cleaning: The translated (or original English) text undergoes further cleaning. This involves converting text to lowercase, removing punctuation and special characters, and eliminating stopwords (common words like "the," "is," "a" that don't add much meaning) to focus on relevant terms.
 


Fig 3 :Cleaned Text
2.2. Topic Modeling + Sentiment Detection
Once reviews are preprocessed, their core meaning and emotional tone are extracted.
•	Topic Modeling with BERTopic: BERTopic is employed to identify underlying themes or topics within the reviews. It leverages multilingual sentence embeddings (using sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) to capture the semantic meaning of each review. Reviews with similar meanings are clustered together, forming distinct topics.
•	Sentiment Analysis with VADER: VADER (Valence Aware Dictionary and sEntiment Reasoner) is used to determine the emotional polarity of each review, classifying it as positive, negative, or neutral. VADER is a lexicon and rule-based sentiment analysis tool well-suited for informal text.
 
Fig 4: Topics of frequency

 
Fig 5: Sentiment labels
2.3. Review Clustering
This step is a direct outcome of the topic modeling and sentiment analysis.
•	Reviews are clustered based on their embeddings (from BERTopic), which inherently groups them by semantic similarity.
•	Each review is then categorized by its assigned topic ID and sentiment label (positive/negative/neutral). This allows for granular analysis, such as understanding the sentiment distribution within specific topics.
 
            Fig 6 : Clustering of reviews
2.4. Generative Response Generation
This is where the AI takes over to craft replies.
•	LLM Selection: A large language model (LLM) like FLAN-T5 (google/flan-t5-base) is used to generate human-like responses.
•	Input to LLM: The LLM receives a structured prompt that includes the detected Topic ID, the Sentiment of the review, and the original (translated) review text.
•	Output: The model generates a polite and empathetic response, typically 1-2 sentences long, tailored to the specific review's context and sentiment. For example, a negative review about a bug might receive an apology and an assurance of investigation.
 
            Fig 7 : Auto-generated response
2.5. Visualization
Visualizations provide a clear overview of the dataset's characteristics.
•	Sentiment Distribution Pie Chart: A pie chart visually represents the overall proportion of positive, negative, and neutral sentiments across all reviews.
•	Word Clouds: Separate word clouds are generated for positive and negative reviews. These clouds highlight the most frequent words associated with each sentiment, offering quick insights into what customers praise or complain about.
 
      Fig 8 : Sentiment Distribution
 
                    Fig 9: Word cloud
2.6. Streamlit App (Optional but Powerful)
An interactive Streamlit web application provides a user-friendly interface for real-time analysis.

•	Interactivity: Users have the option to edit the auto-generated response and copy it to their clipboard, allowing for human oversight and integration into existing workflows.
•	 
Conclusion
This project successfully developed a Multilingual Sentiment-Aware Review Response Generator, demonstrating a robust pipeline for automating customer feedback. By combining language detection, translation, topic modeling (BERTopic), sentiment analysis (VADER), and generative AI (FLAN-T5), the system can efficiently process diverse customer reviews and produce personalized, empathetic responses. The Streamlit application further enhances its utility by providing an interactive interface for real-time analysis and response generation.
The core achievement lies in transforming raw, multilingual customer feedback into actionable insights and automated communication. This system has significant potential to enhance customer satisfaction by providing timely and relevant responses, reduce operational costs for businesses by automating repetitive tasks, and improve data analysis by categorizing feedback into understandable topics and sentiments.



