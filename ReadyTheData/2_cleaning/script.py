import pandas as pd

# Ask user how many CSV files to merge
num_files = int(input("How many CSV files do you want to merge and clean? "))

dataframes = []

# Ask user for file names
for i in range(num_files):
    file_name = input(f"Enter name of CSV file {i+1} (with extension): ")
    
    try:
        df = pd.read_csv(file_name)
        
        # Check if required columns exist
        required_columns = ['title', 'text', 'propaganda']
        if not all(col in df.columns for col in required_columns):
            print(f"{file_name} does not contain required columns. Skipping.")
            continue
        
        dataframes.append(df)
    
    except FileNotFoundError:
        print(f"{file_name} not found. Skipping.")

# Merge all CSV files
if len(dataframes) == 0:
    print("No valid CSV files were loaded.")
else:
    merged_df = pd.concat(dataframes, ignore_index=True)

    # Remove duplicates based on 'title'
    cleaned_df = merged_df.drop_duplicates(subset='title', keep='first')

    # Save the cleaned dataset
    cleaned_df.to_csv("output.csv", index=False)

    print("\nFiles merged successfully!")
    print(f"Original rows: {len(merged_df)}")
    print(f"Rows after removing duplicate titles: {len(cleaned_df)}")
    print("Cleaned file saved as 'output.csv'")