import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from preprocessing import preprocess_data
import os

def run_eda(file_path):
    X, y, le, features = preprocess_data(file_path)
    df = X.copy()
    df['Diagnosis'] = le.inverse_transform(y)
    
    if not os.path.exists('plots'):
        os.makedirs('plots')
        
    # 1. Class Distribution
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x='Diagnosis', palette='viridis')
    plt.title('Class Distribution')
    plt.savefig('plots/class_distribution.png')
    plt.close()
    
    # 2. Correlation Heatmap
    plt.figure(figsize=(12, 10))
    sns.heatmap(X.corr(), annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Feature Correlation Heatmap')
    plt.savefig('plots/correlation_heatmap.png')
    plt.close()
    
    # 3. HbA2 Distribution by Class
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x='Diagnosis', y='HbA2')
    plt.title('HbA2 Levels by Diagnosis')
    plt.savefig('plots/hba2_distribution.png')
    plt.close()
    
    # 4. RBC vs HB scatter plot
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='RBC', y='HB', hue='Diagnosis', alpha=0.5)
    plt.title('RBC vs HB Levels')
    plt.savefig('plots/rbc_vs_hb.png')
    plt.close()

    print("EDA plots saved in 'plots/' directory.")

if __name__ == "__main__":
    run_eda('data/HPLC data.csv')
