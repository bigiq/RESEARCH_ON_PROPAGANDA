import pandas as pd

def process_csv(input_file, output_file):
    # 1. Read the original CSV file
    df = pd.read_csv(input_file)
    
    # 2. Define the exact columns you want to keep
    columns_to_keep = [
         
        "title", "text", "propaganda"
    ]
    
    # Optional: Check if all expected columns are actually in the file 
    # to avoid errors if the file is slightly different
    existing_columns = [col for col in columns_to_keep if col in df.columns]
    
    # Filter the dataframe to only include these columns
    df = df[existing_columns]
    
    # 3. Add the new 'propaganda' column and set all values to -1
    #df["propaganda"] = -1
    
    # 4. Save the modified dataframe to a new CSV file
    # index=False prevents pandas from writing row numbers as a new column
    df.to_csv(output_file, index=False)
    
    print(f"Success! Processed data saved to {output_file}")

# Run the function
if __name__ == "__main__":
    input_filename = "cleaned.csv"
    output_filename = "cleaned_data.csv" 
    
    process_csv(input_filename, output_filename)