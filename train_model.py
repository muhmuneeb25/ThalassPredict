import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib
from preprocessing import preprocess_data
import os

def train_and_evaluate(file_path):
    X, y, le, features = preprocess_data(file_path)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight='balanced'),
        "Decision Tree": DecisionTreeClassifier(class_weight='balanced'),
        "Random Forest": RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42),
        "SVM": SVC(probability=True, class_weight='balanced')
    }
    
    best_model = None
    best_accuracy = 0
    results = {}

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        
        results[name] = {
            "Accuracy": acc,
            "Report": classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
        }
        
        print(f"{name} Accuracy: {acc:.4f}")
        
        if acc > best_accuracy:
            best_accuracy = acc
            best_model = model
            best_model_name = name

    print(f"\nBest Model: {best_model_name} with Accuracy: {best_accuracy:.4f}")
    
    # Save the best model
    if not os.path.exists('models'):
        os.makedirs('models')
    joblib.dump(best_model, 'models/thalassemia_model.pkl')
    
    # Save results for summary
    joblib.dump(results, 'models/training_results.pkl')
    
    return best_model, results

if __name__ == "__main__":
    train_and_evaluate('data/HPLC data.csv')
