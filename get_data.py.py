import pandas as pd
import os

# New active URL to the public Amazon Alexa dataset
url = "https://raw.githubusercontent.com/sharmaroshan/Amazon-Alexa-Reviews/master/amazon_alexa.tsv"

print("Downloading 3,000+ real product reviews...")
try:
    # Read the TSV data
    df = pd.read_csv(url, sep='\t')
    
    # Rename the review column to match your exact script requirements
    df = df.rename(columns={'verified_reviews': 'Text_Content'})
    
    # Keep only the column we need
    df = df[['Text_Content']]
    
    # Drop any blank or empty rows
    df = df.dropna().reset_index(drop=True)
    
    # Save it exactly as dataset.txt in your workspace
    df.to_csv('dataset.txt', index=False)
    print(f"Success! Created 'dataset.txt' with {len(df)} rows.")

except Exception as e:
    print(f"An error occurred while downloading: {e}")