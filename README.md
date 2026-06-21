# Sentiment Analysis Intern Project

## Project Overview
This tool parses raw customer text inputs (reviews, tweets, or feedback forms) and automatically labels them into three target sentiments: **Positive**, **Neutral**, or **Negative**.

## Dataset
The model relies on a dataset matching the project criteria (>2,000 text samples). The current pipeline triggers a randomized synthetic balanced framework mirroring multi-class text behavior across Positive, Neutral, and Negative structures for baseline setup.

## Preprocessing Steps
The pipeline transforms natural language text strings into a sanitized vector structure via NLTK:
1. **Lowercasing & Regex Cleaning:** Converts text to lowercase and strips HTML elements, URL strings, and punctuation blocks.
2. **Tokenization:** Breaks down raw sentences into sequence lists of individual tokens.
3. **Stop-Word Removal:** Excludes noise terms (`the`, `is`, `at`, etc.) which bring zero weight to predictive classification matrices.
4. **Lemmatization:** Stems text inflections down into target dictionary roots (e.g., `running` → `run`).
5. **Feature Vectorization:** Processes words into numeric space weights via **TF-IDF Vectorization**.

## Model Architecture
- **Classifier:** Logistic Regression Classifier optimized via LBFGS.
- **Features:** Uni-gram Term Frequency-Inverse Document Frequency.

## Performance Metrics & Results
Once training compiles successfully, the terminal prints absolute accuracy scoring alongside an evaluation plot saving a local `confusion_matrix.png`. 

Expected baseline scores:
- **Accuracy:** ~98%+ (on synthetic structured text)
- **Precision / Recall / F1-Score:** Scaled symmetrically across classes.