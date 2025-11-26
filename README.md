# Heart Disease Classification & Prediction System

A comprehensive machine learning project that predicts heart disease risk using multiple algorithms and provides an interactive web interface for real-time predictions.

## Project Overview

This project implements a heart disease classification system that:
- Trains multiple ML models on heart disease data
- Compares model performance with detailed metrics
- Provides a user-friendly web interface for predictions
- Generates personalized health recommendations

## Dataset Features

The model uses the following medical parameters:
- **Age**: Patient age (18-100 years)
- **Sex**: Gender (M/F)
- **ChestPainType**: Type of chest pain (ATA, NAP, ASY, TA)
- **RestingBP**: Resting blood pressure (80-200 mmHg)
- **Cholesterol**: Serum cholesterol (100-400 mg/dl)
- **FastingBS**: Fasting blood sugar > 120 mg/dl (0/1)
- **RestingECG**: Resting electrocardiogram (Normal, ST, LVH)
- **MaxHR**: Maximum heart rate achieved (60-220)
- **ExerciseAngina**: Exercise induced angina (Y/N)
- **Oldpeak**: ST depression induced by exercise (0.0-6.0)
- **ST_Slope**: Slope of peak exercise ST segment (Up, Flat, Down)

## Installation & Setup

### Prerequisites
- Python 3.8+
- pip package manager

### 1. Clone the Repository
```bash
git clone <repository-url>
cd Heart_Disease_Classification
```

### 2. Create Virtual Environment
```bash
python -m venv myenv
# Windows
myenv\Scripts\activate
# macOS/Linux
source myenv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Install XGBoost (Optional)
```bash
pip install xgboost
```

## Required Dependencies

```
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.4.0
seaborn>=0.11.0
scikit-learn>=1.0.0
flask>=2.0.0
joblib>=1.0.0
xgboost>=1.5.0 (optional)
```

## Usage

### Training Models

1. **Prepare Dataset**: Place your heart disease dataset as `Data_sets/heart.csv`

2. **Run Training Notebook**: Execute all cells in `Heart_Disease_Classification.ipynb`
   ```bash
   jupyter notebook Heart_Disease_Classification.ipynb
   ```

3. **Model Outputs**: Trained models will be saved in `ML_MODEL/` directory

### Web Application

1. **Start Flask Server**:
   ```bash
   python app.py
   ```

2. **Access Interface**: Open browser to `http://localhost:5000`

3. **Make Predictions**: Fill in patient data and get instant risk assessment

## Project Structure

```
Heart_Disease_Classification/
├── app.py                              # Flask web application
├── Heart_Disease_Classification.ipynb  # ML training notebook
├── requirements.txt                    # Python dependencies
├── .gitignore                          # Git ignore rules
├── README.md                           # Project documentation
├── templates/
│   └── index.html                      # Web interface template
├── Data_sets/
│   └── heart.csv                       # Heart disease dataset
└── ML_MODEL/                           # Saved trained models
    ├── Logistic Regression.pkl
    ├── Decision Tree.pkl
    ├── Random Forest.pkl
    ├── SVM.pkl
    └── XGBoost.pkl
```

## Machine Learning Pipeline

### 1. Data Preprocessing
```python
# Categorical encoding
categorical = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
# Numerical scaling
numerical = ["RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]

preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ("num", StandardScaler(), numerical)
])
```

### 2. Model Training & Evaluation
- Cross-validation for model selection
- Performance metrics: Accuracy, Precision, Recall, F1-score
- Visualization: Confusion matrices, ROC curves

### 3. Model Comparison
- Side-by-side accuracy comparison
- Best performing model identification
- Ensemble prediction averaging

## Web Interface Features

### Risk Assessment Dashboard
- **Overall Risk Score**: Averaged across all models
- **Individual Model Predictions**: Detailed breakdown per algorithm
- **Risk Visualization**: Interactive bar charts and probability displays

### Health Recommendations Engine
- **Diet Advice**: Nutrition guidelines based on risk factors
- **Exercise Plans**: Cardiovascular fitness recommendations
- **Lifestyle Changes**: Smoking cessation, stress management
- **Medical Follow-up**: Professional consultation guidance

## Model Performance

Typical accuracy ranges:
- **Random Forest**: 85-90%
- **Logistic Regression**: 82-87%
- **SVM**: 83-88%
- **XGBoost**: 86-91%
- **Decision Tree**: 78-83%

## 🚨 Important Disclaimers

⚠️ **Medical Disclaimer**: This system is for educational and research purposes only. It should not be used as a substitute for professional medical advice, diagnosis, or treatment.

⚠️ **Data Privacy**: Ensure patient data is handled according to healthcare privacy regulations (HIPAA, GDPR).

## Acknowledgments

- UCI Machine Learning Repository for the heart disease dataset
- Scikit-learn community for ML algorithms
- Flask development team for the web framework
- Contributors to open-source ML libraries