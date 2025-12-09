import os
import pandas as pd
from extract_titanic import extract_data

def transform_data(raw_path):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    staged_dir = os.path.join(base_dir, 'data', 'staged')
    os.makedirs(staged_dir, exist_ok=True)

    df = pd.read_csv(raw_path)

    # 1. Handle missing values 
    numeric_cols = ["age", "sibsp", "parch", "fare"]

    # Fill missing numeric values with median
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    # Fill missing embark_town with mode
    df['embark_town'] = df['embark_town'].fillna(df['embark_town'].mode()[0])

    # 2. Feature engineering
    df['family_size'] = df['sibsp'] + df['parch'] + 1
    df['is_alone'] = (df['family_size'] == 1).astype(int)
    df['fare_per_person'] = df['fare'] / df['family_size']

    # Avoid division by zero if fare = 0 (rare but safe)
    df['age_fare_ratio'] = (df['age'] / (df['fare'] + 1))

    # 3. Drop unnecessary columns
    df.drop(columns=['deck','embark_town','who','class','sex','pclass','alive','alone','adult_male','embarked'], inplace=True, errors='ignore')

    # Save data
    staged_path = os.path.join(staged_dir, 'titanic_transformed.csv')
    df.to_csv(staged_path, index=False)
    print(f"Data transformed and saved at: {staged_path}")

    return staged_path

if __name__ == "__main__":
    raw_path = extract_data()
    transform_data(raw_path)
