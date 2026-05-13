import pandas as pd
import os

def merge_and_clean_csvs():
    # 1. Ask about how many files (csv) to give as input
    try:
        num_input = input("How many CSV files would you like to merge? ")
        num_files = int(num_input)
    except ValueError:
        print("Error: Please enter a valid integer for the number of files.")
        return

    file_names = []
    # 2. Ask for the names of those files (csv)
    for i in range(num_files):
        name = input(f"Enter the name/path of CSV file #{i+1}: ").strip()
        # Add .csv extension if user forgot it
        if not name.lower().endswith('.csv'):
            name += '.csv'
        file_names.append(name)

    dataframes = []
    
    # Load and collect the dataframes
    for file in file_names:
        if os.path.exists(file):
            print(f"Loading {file}...")
            try:
                # Try reading with different encodings
                df = None
                encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252', 'gbk']
                for encoding in encodings:
                    try:
                        df = pd.read_csv(file, encoding=encoding)
                        break
                    except (UnicodeDecodeError, UnicodeError):
                        continue
                
                if df is None:
                    # If all encodings fail, use latin-1 with error handling
                    df = pd.read_csv(file, encoding='latin-1', encoding_errors='replace')
                
                dataframes.append(df)
            except Exception as e:
                print(f"Error reading {file}: {e}")
        else:
            print(f"Warning: File '{file}' was not found. Skipping...")

    if not dataframes:
        print("No valid dataframes loaded. Execution stopped.")
        return

    # 3. Merge (concatenate) the dataframes
    print("\nMerging data...")
    merged_df = pd.concat(dataframes, ignore_index=True)

    # 4. Preprocess: Remove rows where BOTH "title" and "text" are empty
    # Requirement: if a data is empty in both "title" and "text" column, the data should be removed.
    before_empty_removal = len(merged_df)
    merged_df = merged_df.dropna(subset=['title', 'text'], how='all')
    after_empty_removal = len(merged_df)
    
    print(f"Preprocessing: Removed {before_empty_removal - after_empty_removal} rows that had empty titles AND text.")

    # 5. Check for duplicates and remove them
    before_dup_removal = len(merged_df)
    merged_df = merged_df.drop_duplicates()
    after_dup_removal = len(merged_df)
    
    print(f"Duplicates: Removed {before_dup_removal - after_dup_removal} duplicate rows.")

    # 6. Save and output the merged file
    output_filename = "merged_output.csv"
    merged_df.to_csv(output_filename, index=False)
    
    print("-" * 30)
    print(f"Final Row Count: {len(merged_df)}")
    print(f"Success! The merged and cleaned file is saved as: {output_filename}")

if __name__ == "__main__":
    merge_and_clean_csvs()