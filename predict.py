import pandas as pd
import joblib
import numpy as np

def make_prediction(patient_data):
    """
    Takes in a dictionary of patient data and returns the predicted diagnosis.
    """
    print("\n--- Running Prediction ---")
    # Load the trained model and resources
    try:
        model = joblib.load('thalassemia_model.pkl')
        label_encoder = joblib.load('label_encoder.pkl')
        feature_names = joblib.load('feature_names.pkl')
    except FileNotFoundError:
        print("Error: Model files not found. Please run 'train.py' first.")
        return

    # Convert the input dictionary into a pandas DataFrame (single row)
    input_df = pd.DataFrame([patient_data])
    
    # Map the categorical fields just like we did in training
    if 'Gender' in input_df.columns:
        input_df['Gender'] = input_df['Gender'].map({'Male': 1, 'Female': 0}).fillna(0)
    if 'Weekness' in input_df.columns:
        input_df['Weekness'] = input_df['Weekness'].map({'Yes': 1, 'No': 0}).fillna(0)
    if 'Jaundice' in input_df.columns:
        input_df['Jaundice'] = input_df['Jaundice'].map({'Yes': 1, 'No': 0}).fillna(0)
        
    # Ensure columns match exactly the features the model was trained on
    # If the user left out some lab values (like Unknown), we fill them with 0 (or median if we saved it)
    for col in feature_names:
        if col not in input_df.columns:
            input_df[col] = 0.0 # Default fallback if field is missing
            
    # Reorder columns to match training set exactly
    input_df = input_df[feature_names]

    # Predict using the model
    prediction_encoded = model.predict(input_df)[0]
    
    # Get the probability/confidence score
    probabilities = model.predict_proba(input_df)[0]
    confidence = np.max(probabilities) * 100

    # Decode the numerical prediction back into the readable diagnosis string
    diagnosis = label_encoder.inverse_transform([prediction_encoded])[0]
    
    print(f"Predicted Diagnosis: {diagnosis}")
    print(f"Confidence: {confidence:.2f}%")
    return diagnosis, confidence

if __name__ == "__main__":
    # Example: A patient enters these values on your Streamlit app
    # This represents a hypothetical patient with elevated HbA2 (classic Beta Thalassemia Carrier marker)
    sample_patient = {
        'Age': 24.5,            # Converted age (24 yrs 6 months)
        'Gender': 'Female',     # Male / Female
        'Weekness': 'Yes',      # Yes / No
        'Jaundice': 'No',       # Yes / No
        'HbA0': 86.0,
        'HbA2': 5.8,            # ⚠️ High HbA2 (Normal is ~2-3.5%)
        'HbF': 1.2,             # Slightly elevated
        'S-Window': 0.0,
        'Unknown': 0.0,
        'RBC': 4.5,
        'HB': 9.2,              # Low hemoglobin (Anemia)
        'MCV': 65.5,            # ⚠️ Low MCV (Microcytic)
        'MCH': 20.1,            # ⚠️ Low MCH (Hypochromic)
        'MCHC': 30.5,
        'RDWcv': 15.0           # Elevated RDW
    }
    
    print("Patient Input Data:")
    for k, v in sample_patient.items():
        print(f"  {k}: {v}")
        
    make_prediction(sample_patient)
