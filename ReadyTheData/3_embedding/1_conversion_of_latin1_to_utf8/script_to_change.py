import pandas as pd

# Read with latin-1 encoding, write with UTF-8
df = pd.read_csv('propaganda_dataset.csv', encoding='latin-1')
df.to_csv('propaganda_dataset.csv', index=False, encoding='utf-8')
print("File converted to UTF-8!")