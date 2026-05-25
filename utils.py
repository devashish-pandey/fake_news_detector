# utils.py
# This file contains helper functions used by both train_model.py and app.py

import re  # 're' is Python's built-in regex (pattern matching) library

def clean_text(text):
    """
    Cleans raw news text so the model can understand it better.
    
    Steps:
    1. Lowercase everything  → 'NEWS' becomes 'news'
    2. Remove URLs          → 'http://...' removed
    3. Remove punctuation   → '!', '.', ',' removed
    4. Remove numbers       → '123' removed
    5. Remove extra spaces  → '  hello  ' becomes 'hello'
    """
    
    # Step 1: Convert all letters to lowercase
    text = text.lower()
    
    # Step 2: Remove URLs (anything starting with http or www)
    text = re.sub(r'http\S+|www\S+', '', text)
    
    # Step 3: Remove punctuation and special characters
    # [^a-z\s] means: remove anything that is NOT a letter or space
    text = re.sub(r'[^a-z\s]', '', text)
    
    # Step 4: Remove extra whitespace (multiple spaces → single space)
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def get_suspicious_keywords():
    """
    Returns a list of words commonly found in fake news.
    Used in the UI to highlight suspicious words in user's input.
    """
    return [
        'breaking', 'shocking', 'exclusive', 'secret', 'conspiracy',
        'hoax', 'fraud', 'corrupt', 'exposed', 'unbelievable', 'miracle',
        'banned', 'censored', 'they dont want you to know', 'wake up',
        'share before deleted', 'anonymous', 'leaked', 'whistleblower',
        'cover-up', 'agenda', 'propaganda', 'fake', 'lie', 'rigged',
        'deep state', 'illuminati', 'crisis actor', 'false flag'
    ]


def highlight_keywords(text, keywords):
    """
    Finds suspicious keywords in the text and returns them as a list.
    The app.py will display these to the user as a warning.
    """
    text_lower = text.lower()
    found = []
    
    for word in keywords:
        if word in text_lower:
            found.append(word)
    
    return found