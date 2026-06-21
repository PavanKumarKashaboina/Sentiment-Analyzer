import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download necessary resources
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

# Setup components
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# Retain essential negation words as seen in your configuration
important_words = {'not', 'no', 'never', 'nor', 'none', "isn't", "aren't", 
                   "wasn't", "weren't", "hasn't", "haven't", "hadn't", 
                   "doesn't", "don't", "didn't", "won't", "wouldn't"}
stop_words = stop_words - important_words

def clean_text(text):
    if not isinstance(text, str):
        return ""
    
    # Advanced cleaning matching your source file regex patterns
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.strip()
    
    # Tokenization
    tokens = word_tokenize(text)
    
    # Lemmatization & Stopword filtering
    cleaned_tokens = []
    for word in tokens:
        if word not in stop_words:
            # Lemmatize verbs down to root form (e.g., 'was' -> 'be')
            lemma = lemmatizer.lemmatize(word, pos='v')
            # Lemmatize nouns/adjectives
            lemma = lemmatizer.lemmatize(lemma)
            cleaned_tokens.append(lemma)
            
    return " ".join(cleaned_tokens)