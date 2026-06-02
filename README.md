<!-- # Thalassemia Prediction System 🩺

An end-to-end AI-based system to predict Thalassemia status (Normal, Carrier, or Suspected) using clinical HPLC data.

## 🚀 Features
- **Data Preprocessing:** Handles complex age formats and clinical diagnosis mapping.
- **EDA:** Detailed visualizations of medical parameters.
- **Model Training:** Comparative analysis of Logistic Regression, Decision Tree, Random Forest, and SVM.
- **Web App:** Modern, mobile-responsive Streamlit dashboard for real-time predictions.

## 📁 Project Structure
- `data/`: Contains the `HPLC data.csv`.
- `models/`: Saved models and encoders.
- `plots/`: Generated EDA visualizations.
- `preprocessing.py`: Data cleaning and transformation logic.
- `eda.py`: Exploratory Data Analysis script.
- `train_model.py`: Model training and evaluation script.
- `app.py`: Streamlit application.
- `requirements.txt`: Project dependencies.

## 🛠️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone <repo-url>
   cd ThalassPredict
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the Model:**
   ```bash
   python train_model.py
   ```

4. **Run EDA (Optional):**
   ```bash
   python eda.py
   ```

5. **Run the Streamlit App:**
   ```bash
   streamlit run app.py
   ```

## 🌐 Deployment
This project is ready for deployment on **Streamlit Cloud**.
1. Push the code to a GitHub repository.
2. Connect the repository to Streamlit Cloud.
3. Ensure `requirements.txt` is in the root directory.
