import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os

def parse_age(age_str):
    if pd.isna(age_str) or not isinstance(age_str, str):
        return np.nan
    
    years = 0
    months = 0
    
    y_match = re.search(r'(\d+)\s*Yrs', age_str, re.IGNORECASE)
    if y_match:
        years = int(y_match.group(1))
        
    m_match = re.search(r'(\d+)\s*month', age_str, re.IGNORECASE)
    if m_match:
        months = int(m_match.group(1))
        
    return years + (months / 12.0)

def map_diagnosis(diag):
    diag = str(diag).strip()
    
    normal_labels = ['Normal']
    carrier_labels = [
        'Beta Thalassaemia carrier', 
        'HbE carrier', 
        'HbS carrier', 
        'HPFH trait', 
        'Delta beta carrier'
    ]
    suspected_labels = [
        'HbE disease', 
        'HbE-Beta Thalassaemia', 
        'Beta Thalassaemia major', 
        'Beta trait with high foetal haemoglobin', 
        'HbS-Beta Thalassaemia', 
        'HbD disease'
    ]
    
    if diag in normal_labels:
        return 'Normal'
    elif diag in carrier_labels:
        return 'Carrier'
    elif diag in suspected_labels:
        return 'Thalassemia Suspected'
    else:
        # Default fallback for any other unexpected labels
        return 'Normal'

def preprocess_data(file_path):
    df = pd.read_csv(file_path)
    
    # 1. Cleaning Target
    df['Diagnosis'] = df['Diagnosis'].apply(map_diagnosis)
    
    # 2. Parsing Age
    df['Age'] = df['Age'].apply(parse_age)
    df['Age'] = df['Age'].fillna(df['Age'].median())
    
    # 3. Handling Categorical Features
    df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0}).fillna(0)
    df['Weekness'] = df['Weekness'].map({'Yes': 1, 'No': 0}).fillna(0)
    df['Jaundice'] = df['Jaundice'].map({'Yes': 1, 'No': 0}).fillna(0)
    
    # 4. Feature Selection (Removing non-predictive/high cardinality columns)
    features = ['Age', 'Gender', 'HbA0', 'HbA2', 'HbF', 'S-Window', 'Unknown', 'RBC', 'HB', 'MCV', 'MCH', 'MCHC', 'RDWcv', 'Weekness', 'Jaundice']
    X = df[features]
    y = df['Diagnosis']
    
    # 5. Label Encoding Target
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Save encoders and feature names for later use in App
    if not os.path.exists('models'):
        os.makedirs('models')
    joblib.dump(le, 'models/label_encoder.pkl')
    joblib.dump(features, 'models/feature_names.pkl')
    
    return X, y_encoded, le, features

if __name__ == "__main__":
    X, y, le, features = preprocess_data('data/HPLC data.csv')
    print("Preprocessing complete.")
    print(f"Features: {features}")
    print(f"Target classes: {le.classes_}")
