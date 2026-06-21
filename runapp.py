import streamlit as st
import joblib
import os
import pandas as pd
from preprocess import clean_text

st.set_page_config(page_title="Twitter Sentiment Analyzer", page_icon="🐦", layout="centered")

@st.cache_resource
def load_assets():
    if os.path.exists('sentiment_model.pkl') and os.path.exists('tfidf.pkl'):
        model = joblib.load('sentiment_model.pkl')
        tfidf = joblib.load('tfidf.pkl')
        return model, tfidf
    return None, None

model, tfidf = load_assets()

# Header matching documentation configuration
st.title("🩵 Sentiment Analyzer Workspace")
st.markdown("Classify user feedback automatically into **Positive**, **Neutral**, or **Negative** categories.")

if model is None or tfidf is None:
    st.error("🚨 Missing model binaries! Please run `python train.py` first to generate your missing model components.")
else:
    # Sidebar navigation option for single or batch mode
    app_mode = st.sidebar.selectbox("Choose Analysis Mode", ["Single Text Entry", "Batch CSV Upload"])

    # -----------------------------------------------------------------
    # MODE 1: SINGLE TEXT ENTRY
    # -----------------------------------------------------------------
    if app_mode == "Single Text Entry":
        st.subheader("Analyze Individual Feedback")
        tweet_input = st.text_area("Tweet/Review Text:", height=100, placeholder="Type your text feedback here...")
        
        if st.button("Predict Sentiment", type="primary"):
            if not tweet_input.strip():
                st.warning("Please input a valid text string to run verification.")
            else:
                cleaned = clean_text(tweet_input)
                features = tfidf.transform([cleaned])
                
                prediction = model.predict(features)[0]
                probs = model.predict_proba(features)[0]
                labels = model.classes_
                prob_map = dict(zip(labels, probs))
                confidence = prob_map.get(prediction, 0.0) * 100
                
                st.markdown("### Result")
                # Color-coded output according to instructions (Green, Grey, Red) 
                if prediction == "Positive":
                    st.markdown(f"**Sentiment:** :green[Positive 🟢]")
                elif prediction == "Negative":
                    st.markdown(f"**Sentiment:** :red[Negative 🔴]")
                else:
                    st.markdown(f"**Sentiment:** :gray[Neutral ⚪]")
                    
                st.write(f"**Confidence:** {confidence:.2f}%")
                st.progress(float(confidence / 100))

    # -----------------------------------------------------------------
    # MODE 2: BATCH CSV UPLOAD 
    # -----------------------------------------------------------------
    elif app_mode == "Batch CSV Upload":
        st.subheader("Batch Upload Processing ")
        st.write("Upload a `.csv` file containing a column of reviews or tweets.")
        
        uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
        
        if uploaded_file is not None:
            # Read CSV
            df_batch = pd.read_csv(uploaded_file)
            
            st.write("### File Preview")
            st.dataframe(df_batch.head(5))
            
            # Select column dropdown to find target text data
            columns = df_batch.columns.tolist()
            text_col = st.selectbox("Select the column containing the texts/tweets:", columns)
            
            if st.button("Process Batch Predictions", type="primary"):
                with st.spinner("Processing text data and evaluating sentiments..."):
                    # Strip out source markup tags gracefully if present (e.g., )
                    df_batch[text_col] = df_batch[text_col].astype(str).str.replace(r'\\', '', regex=True)
                    
                    # Apply cleaning pipeline
                    cleaned_texts = df_batch[text_col].apply(clean_text)
                    
                    # Vectorize features
                    features_batch = tfidf.transform(cleaned_texts)
                    
                    # Inference
                    predictions = model.predict(features_batch)
                    
                    # Append findings back onto dataframe
                    df_batch['Predicted_Sentiment'] = predictions
                    
                    # Extract highest confidence level per row
                    prob_matrices = model.predict_proba(features_batch)
                    max_confidences = [max(probs) * 100 for probs in prob_matrices]
                    df_batch['Confidence_%'] = max_confidences
                    
                    st.markdown("---")
                    st.success("🎉 Batch Processing Complete!")
                    
                    # 1. Show overall distributions 
                    st.write("### Metric Summary Breakdown")
                    sentiment_counts = df_batch['Predicted_Sentiment'].value_counts()
                    st.bar_chart(sentiment_counts)
                    
                    # 2. Show comprehensive data logs
                    st.write("### Output Results Table")
                    st.dataframe(df_batch[[text_col, 'Predicted_Sentiment', 'Confidence_%']])
                    
                    # 3. Downloadable output file option
                    csv_output = df_batch.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Download Analyzed Results CSV",
                        data=csv_output,
                        file_name="sentiment_predictions_output.csv",
                        mime="text/csv"
                    )