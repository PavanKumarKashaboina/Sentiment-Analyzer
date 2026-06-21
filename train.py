import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Import our custom text cleaning rules
from preprocess import clean_text

def clean_source_tags(text):
    if not isinstance(text, str):
        return ""
    return text.replace("\\", "")

def main():
    # Fix: Point to dataset.txt instead of the missing Amazon_Reviews.csv
    dataset_path = 'dataset.txt'
    
    if not os.path.exists(dataset_path):
        print(f"Error: '{dataset_path}' not found. Please ensure it is in the workspace root.")
        return

    print(f"Reading dataset from {dataset_path}...")
    df = pd.read_csv(dataset_path)
    
    # Strip any extra whitespace from column names
    df.columns = df.columns.str.strip()
    
    if 'Text_Content' not in df.columns:
        print("Error: 'Text_Content' column missing from dataset.")
        return

    # Clean up the tags inside the text strings before processing
    df['Text_Content'] = df['Text_Content'].apply(clean_source_tags)

    print("Mapping labels to sentiments...")
    def assign_sentiment(text):
        text_lower = str(text).lower()
        
        # 1. Greatly expanded word lists
        pos_words = {
            'love', 'excellent', 'perfect', 'best', 'recommend', 'exceed', 'satisfied', 'wow', 'success',
            'great', 'awesome', 'amazing', 'fantastic', 'good', 'happy', 'wonderful', 'outstanding', 
            'efficient', 'helpful', 'superb', 'glad', 'enjoy', 'impressed', 'brilliant', 'pleased'
        }
        
        neg_words = {
            'disappoint', 'crash', 'ruin', 'bug', 'lag', 'unusable', 'terrible', 'broken', 'horrible', 
            'avoid', 'confusing', 'dislike', 'waste', 'frustrating', 'trust', 'hate', 'worst', 'poor', 
            'fail', 'awful', 'annoying', 'useless', 'defect', 'broken', 'garbage', 'slow', 'pain'
        }
        
        # Explicit neutral-pointing markers 
        neutral_words = {
            'ok', 'okay', 'average', 'mediocre', 'fine', 'normal', 'standard', 'moderate', 'basic',
            'acceptable', 'fair', 'expected', 'regular', 'ordinary', 'typical', 'alternative'
        }
        
        # Count keyword occurrences to determine the strongest signal
        pos_count = sum(1 for w in pos_words if w in text_lower)
        neg_count = sum(1 for w in neg_words if w in text_lower)
        neu_count = sum(1 for w in neutral_words if w in text_lower)
        
        # Fallback evaluation logic based on counts
        if neg_count > pos_count and neg_count > neu_count:
            return 'Negative'
        elif pos_count > neg_count and pos_count > neu_count:
            return 'Positive'
        elif neu_count > 0:
            return 'Neutral'
        else:
            # Absolute fallback if no clear keywords are hit
            return 'Neutral'

    df['sentiment'] = df['Text_Content'].apply(assign_sentiment)

    print("Cleaning dataset strings...")
    df['cleaned_text'] = df['Text_Content'].apply(clean_text)
    
    # Check class distributions
    print("\nData distribution after keyword matching:")
    print(df['sentiment'].value_counts())
    
    # Data Split
    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned_text'], df['sentiment'], test_size=0.25, random_state=42, stratify=df['sentiment']
    )
    
    # TF-IDF Vectorization - tuned parameters for better feature representation
    tfidf = TfidfVectorizer(max_features=2500, ngram_range=(1, 2), sublinear_tf=True, stop_words='english')
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    
    # Train Logistic Regression with optimization tweaks
    model = LogisticRegression(max_iter=2000, C=2.0, class_weight='balanced')
    model.fit(X_train_tfidf, y_train)
    
    # Predictions & Calculations
    y_pred = model.predict(X_test_tfidf)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
    
    # Print metrics to Terminal
    print("\n-------------------------------------------")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print("-------------------------------------------\n")
    
    # Save Model Weights
    joblib.dump(model, 'sentiment_model.pkl')
    joblib.dump(tfidf, 'tfidf.pkl')
    
    # --- GRAPH 1: Confusion Matrix ---
    labels = sorted(list(set(df['sentiment'])))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.close()
    
    # --- GRAPH 2: Metrics Bar Graph ---
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    metrics_values = [acc, prec, rec, f1]
    
    plt.figure(figsize=(6, 4))
    plt.bar(metrics_names, metrics_values, color='#0083B0', width=0.6)
    plt.ylim(0, 1.1)
    for i, val in enumerate(metrics_values):
        plt.text(i, val + 0.02, f"{val:.2f}", ha='center', va='bottom', fontsize=10)
    plt.title('Model Performance Overview')
    plt.tight_layout()
    plt.savefig('metrics_graph.png')
    plt.close()
    
    print("Successfully generated: 'confusion_matrix.png' and 'metrics_graph.png'")

if __name__ == '__main__':
    main()