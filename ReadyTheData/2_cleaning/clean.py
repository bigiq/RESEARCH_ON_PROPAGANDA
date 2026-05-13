import pandas as pd

try:
    # Read the input CSV file with latin-1 encoding
    df = pd.read_csv("input.csv", encoding="latin-1")

    # Remove completely empty rows
    df = df.dropna(how="all")

    # Check if 'title' and 'text' columns exist
    if "title" not in df.columns:
        print("Error: 'title' column not found in input.csv")
    elif "text" not in df.columns:
        print("Error: 'text' column not found in input.csv")
    else:
        # Remove rows where title or text is empty
        df = df.dropna(subset=["title", "text"])
        #cleaned_df = df.dropna(subset=["title", "text", "propaganda"])
        # Remove duplicate titles
        cleaned_df = df.drop_duplicates(subset="title", keep="first")
        
        # Remove rows with non-numeric values in propaganda column
        #cleaned_df = cleaned_df[pd.to_numeric(cleaned_df["propaganda"], errors="coerce").notna()]

        # Save the cleaned file
        cleaned_df.to_csv("cleaned.csv", index=False)

        # Print summary
        print("Cleaning completed!")
        print(f"Original rows: {len(df)}")
        print(f"Rows after removing duplicates: {len(cleaned_df)}")
        print("Cleaned file saved as 'cleaned.csv'")

except FileNotFoundError:
    print("Error: input.csv file not found.")