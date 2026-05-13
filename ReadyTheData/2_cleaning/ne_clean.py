import pandas as pd
import re

# 1. Load the data
# We use lineterminator to help pandas correctly parse multi-line text fields
try:
    df = pd.read_csv('cleaned.csv', engine='python', on_bad_lines='skip')
except Exception as e:
    print(f"Error loading CSV: {e}")
    exit()

# Ensure we only keep title and text columns (ignoring any garbage columns created by bad line breaks)
if 'title' in df.columns and 'text' in df.columns:
    df = df[['title', 'text']]
else:
    print("Error: Columns 'title' and 'text' not found. Check your CSV headers.")
    exit()

# 2. Drop rows where either 'title' or 'text' is missing (NaN)
df = df.dropna(subset=['title', 'text'])

# 3. Convert to string and strip leading/trailing whitespace
df['title'] = df['title'].astype(str).str.strip()
df['text'] = df['text'].astype(str).str.strip()

# Drop rows that became entirely empty after stripping whitespace
df = df[(df['title'] != '') & (df['text'] != '')]

# 4. Fix common encoding issues (Mojibake) & HTML entities
def fix_encoding(text):
    replacements = {
        "Ã¢â‚¬â„¢": "'",
        "Ã¢â‚¬Å“": '"',
        "Ã¢â‚¬Â": '"',
        "Ã¢â‚¬â€œ": "-",
        "Ã¢â‚¬Â¦": "...",
        "Ã‚Â": " ",
        "&amp;": "&",
        "&gt;": ">",
        "&lt;": "<",
        "&#x200B;": "" # Common invisible Reddit formatting character
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)
    return text

df['title'] = df['title'].apply(fix_encoding)
df['text'] = df['text'].apply(fix_encoding)

# 5. Clean up Markdown links and URLs
def clean_text(text):
    # Convert markdown links like [Click here](http://link.com) to just "Click here"
    text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
    # Remove raw standalone URLs
    text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
    # Replace multiple newlines or spaces with a single space to fix Excel row-splitting issues
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

df['title'] = df['title'].apply(clean_text)
df['text'] = df['text'].apply(clean_text)

# 6. Filter out "meaningless" data based on length
# A meaningful title should have at least 3 words, and a post text at least 5 words.
# Adjust these numbers based on how strict you want to be.
df = df[df['title'].apply(lambda x: len(str(x).split()) >= 3)]
df = df[df['text'].apply(lambda x: len(str(x).split()) >= 5)]

# Final check to ensure URL removal didn't leave empty rows
df = df[(df['title'] != '') & (df['text'] != '')]

# 7. Save the cleaned dataset
# Saving with utf-8-sig ensures Excel opens it correctly without messing up the characters again
df.to_csv('final_cleaned_dataset.csv', index=False, encoding='utf-8-sig')

print("Data cleaning complete!")
print(f"Total meaningful rows retained: {len(df)}")