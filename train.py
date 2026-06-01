import pandas as pd
import numpy as np
import joblib
import re
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

def parse_age(age_string):
    """
    Converts age strings like '14 Yrs 11 month' into a single float representing years.
    """
    if pd.isna(age_string):
        return np.nan
    
    age_string = str(age_string).lower().strip()
    
    # Extract numbers using regex
    numbers = re.findall(r'\d+', age_string)
    
    years = 0.0
    months = 0.0
    
    if len(numbers) >= 1:
        years = float(numbers[0])
    if len(numbers) >= 2:
        months = float(numbers[1])
        
    return years + (months / 12.0)

def main():
    print("1. Loading dataset...")
    # Read the dataset
    data_path = 'data/HPLC data.csv'
    df = pd.read_csv(data_path)
    
    # Clean column names (strip whitespace)
    df.columns = df.columns.str.strip()

    print("2. Cleaning data (Dropping non-clinical columns)...")
    # Drop columns that are not useful for medical prediction
    columns_to_drop = ['Sl No', 'Religion', 'Present District']
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns], errors='ignore')
    
    print("3. Preprocessing features...")
    # Convert 'Age' to numerical format
    df['Age'] = df['Age'].apply(parse_age)
    df['Age'] = df['Age'].fillna(df['Age'].median()) # Fill missing ages with median

    # Convert binary categorical variables (Yes/No, Male/Female)
    df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0}).fillna(0) # Default to 0 if unknown
    
    # Note: 'Weekness' is spelled as 'Weekweakness' in the dataset, mapping Yes=1, No=0
    df['Weekness'] = df['Weekness'].map({'Yes': 1, 'No': 0}).fillna(0)
    df['Jaundice'] = df['Jaundice'].map({'Yes': 1, 'No': 0}).fillna(0)
    
    # Fill any remaining missing values in lab results with the column median
    lab_columns = ['HbA0', 'HbA2', 'HbF', 'S-Window', 'Unknown', 'RBC', 'HB', 'MCV', 'MCH', 'MCHC', 'RDWcv']
    for col in lab_columns:
        if col in df.columns:
            # Convert to numeric in case of any weird formatting, coercing errors to NaN
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col] = df[col].fillna(df[col].median())

    print("4. Encoding Target Variable (Diagnosis)...")
    # Clean the target variable (remove trailing spaces)
    df['Diagnosis'] = df['Diagnosis'].str.strip()
    
    # Encode the diagnosis into numbers
    label_encoder = LabelEncoder()
    df['Diagnosis_Encoded'] = label_encoder.fit_transform(df['Diagnosis'])
    
    # Prepare X (Features) and Y (Target)
    X = df.drop(columns=['Diagnosis', 'Diagnosis_Encoded'])
    y = df['Diagnosis_Encoded']
    
    print(f"Features being used: {list(X.columns)}")
    
    print("5. Splitting dataset into training and testing sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("6. Training the Machine Learning Model (Random Forest)...")
    # Using Random Forest as it works very well on tabular medical data and handles non-linear patterns
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)
    
    print("7. Evaluating Model Performance...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n--- Model Accuracy: {accuracy * 100:.2f}% ---")
    
    # Save the trained model and the label encoder to disk
    print("\n8. Saving model and encoder for future use...")
    joblib.dump(model, 'thalassemia_model.pkl')
    joblib.dump(label_encoder, 'label_encoder.pkl')
    
    # Save the feature names so the prediction script knows what to expect
    joblib.dump(list(X.columns), 'feature_names.pkl')
    
    print("Success! Model saved as 'thalassemia_model.pkl'.")

if __name__ == "__main__":
    main()
