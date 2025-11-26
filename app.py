import os
import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, request, jsonify
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import io
import base64

# Initialize Flask app
app = Flask(__name__)

# Configuration
MODEL_DIR = "ML_MODEL"
MODELS = {
    "Logistic Regression": "Logistic Regression.pkl",
    "Decision Tree": "Decision Tree.pkl", 
    "Random Forest": "Random Forest.pkl",
    "SVM": "SVM.pkl",
    "XGBoost": "XGBoost.pkl"
}

# Feature information for the form
FEATURES = {
    "Age": {"type": "number", "min": 18, "max": 100, "step": 1},
    "Sex": {"type": "select", "options": ["M", "F"]},
    "ChestPainType": {"type": "select", "options": ["ATA", "NAP", "ASY", "TA"]},
    "RestingBP": {"type": "number", "min": 80, "max": 200, "step": 1},
    "Cholesterol": {"type": "number", "min": 100, "max": 400, "step": 1},
    "FastingBS": {"type": "select", "options": [0, 1]},
    "RestingECG": {"type": "select", "options": ["Normal", "ST", "LVH"]},
    "MaxHR": {"type": "number", "min": 60, "max": 220, "step": 1},
    "ExerciseAngina": {"type": "select", "options": ["Y", "N"]},
    "Oldpeak": {"type": "number", "min": 0.0, "max": 6.0, "step": 0.1},
    "ST_Slope": {"type": "select", "options": ["Up", "Flat", "Down"]}
}

# Health recommendations
HEALTH_RECOMMENDATIONS = {
    "diet": [
        "Eat more fruits and vegetables (5-9 servings daily)",
        "Choose whole grains over refined grains",
        "Include healthy fats (avocado, nuts, olive oil)",
        "Reduce sodium intake to less than 2,300mg daily",
        "Limit saturated and trans fats",
        "Eat fish rich in omega-3 fatty acids twice a week"
    ],
    "exercise": [
        "Aim for 150 minutes of moderate exercise weekly",
        "Include both cardio and strength training",
        "Start with walking 30 minutes daily",
        "Try swimming, cycling, or brisk walking",
        "Incorporate stress-reducing activities like yoga"
    ],
    "lifestyle": [
        "Quit smoking and avoid secondhand smoke",
        "Limit alcohol consumption",
        "Maintain healthy weight (BMI 18.5-24.9)",
        "Get 7-9 hours of quality sleep nightly",
        "Manage stress through meditation or hobbies",
        "Monitor blood pressure regularly"
    ],
    "medical": [
        "Regular check-ups with your doctor",
        "Take prescribed medications consistently",
        "Monitor cholesterol levels regularly",
        "Control blood sugar if diabetic",
        "Follow up with cardiologist as recommended"
    ]
}

def load_models():
    """Load all available trained models"""
    loaded_models = {}
    for name, filename in MODELS.items():
        try:
            model_path = os.path.join(MODEL_DIR, filename)
            if os.path.exists(model_path):
                loaded_models[name] = joblib.load(model_path)
                print(f"✓ Loaded {name}")
            else:
                print(f"✗ Model not found: {filename}")
        except Exception as e:
            print(f"✗ Error loading {name}: {e}")
    return loaded_models

def create_prediction_plot(predictions):
    """Create a visualization of model predictions"""
    fig, ax = plt.subplots(figsize=(10, 6))
    models = list(predictions.keys())
    probabilities = [pred['probability'] for pred in predictions.values()]
    colors = ['#FF6B6B' if pred['prediction'] == 1 else '#4ECDC4' for pred in predictions.values()]
    
    bars = ax.bar(models, probabilities, color=colors, alpha=0.7)
    ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.7, label='Decision Threshold (0.5)')
    ax.set_ylabel('Probability of Heart Disease')
    ax.set_title('Heart Disease Prediction Across Models')
    ax.set_ylim(0, 1)
    plt.xticks(rotation=45)
    plt.legend()
    
    # Add value labels on bars
    for bar, prob in zip(bars, probabilities):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{prob:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    
    # Convert plot to base64 for HTML
    img = io.BytesIO()
    plt.savefig(img, format='png', dpi=100, bbox_inches='tight')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()
    
    return f"data:image/png;base64,{plot_url}"

def get_risk_level(probability):
    """Determine risk level based on probability"""
    if probability < 0.3:
        return "low", "text-green-600"
    elif probability < 0.7:
        return "medium", "text-yellow-600"
    else:
        return "high", "text-red-600"

def generate_recommendations(probability, features):
    """Generate personalized recommendations based on prediction and features"""
    recommendations = []
    
    # High risk specific recommendations
    if probability > 0.5:
        recommendations.append({
            "type": "urgent",
            "title": " Immediate Action Recommended",
            "items": [
                "Consult a cardiologist immediately",
                "Consider emergency care if experiencing chest pain",
                "Avoid strenuous physical activity until medically cleared"
            ]
        })
    
    # Feature-based recommendations
    feature_based_recs = []
    
    if features.get('RestingBP', 0) > 140:
        feature_based_recs.append("Monitor blood pressure daily and follow up with your doctor")
    
    if features.get('Cholesterol', 0) > 200:
        feature_based_recs.append("Focus on cholesterol-lowering diet and consider medication")
    
    if features.get('FastingBS', 0) == 1:
        feature_based_recs.append("Manage blood sugar levels through diet and medication")
    
    if features.get('ExerciseAngina', 'N') == 'Y':
        feature_based_recs.append("Discuss exercise limitations with your cardiologist")
    
    if features.get('Oldpeak', 0) > 2:
        feature_based_recs.append("Regular cardiac monitoring recommended")
    
    if feature_based_recs:
        recommendations.append({
            "type": "feature_based",
            "title": " Based on Your Health Metrics",
            "items": feature_based_recs
        })
    
    # General health recommendations
    recommendations.extend([
        {
            "type": "diet",
            "title": " Dietary Recommendations",
            "items": HEALTH_RECOMMENDATIONS["diet"]
        },
        {
            "type": "exercise",
            "title": " Exercise Plan",
            "items": HEALTH_RECOMMENDATIONS["exercise"]
        },
        {
            "type": "lifestyle",
            "title": " Lifestyle Changes",
            "items": HEALTH_RECOMMENDATIONS["lifestyle"]
        },
        {
            "type": "medical",
            "title": " Medical Follow-up",
            "items": HEALTH_RECOMMENDATIONS["medical"]
        }
    ])
    
    return recommendations

# Load models at startup
print("Loading trained models...")
models = load_models()
print(f"Successfully loaded {len(models)} models")

@app.route('/')
def index():
    return render_template('index.html', features=FEATURES, models=list(models.keys()))

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        form_data = request.form.to_dict()
        
        # Convert numerical fields
        numerical_fields = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
        for field in numerical_fields:
            form_data[field] = float(form_data[field])
        
        # Convert FastingBS to int
        form_data['FastingBS'] = int(form_data['FastingBS'])
        
        # Create input DataFrame
        input_df = pd.DataFrame([form_data])
        
        # Get predictions from all models
        predictions = {}
        for model_name, model in models.items():
            try:
                probability = model.predict_proba(input_df)[0, 1]
                prediction = int(probability > 0.5)
                risk_level, risk_color = get_risk_level(probability)
                
                predictions[model_name] = {
                    'prediction': prediction,
                    'probability': probability,
                    'risk_level': risk_level,
                    'risk_color': risk_color
                }
            except Exception as e:
                predictions[model_name] = {
                    'prediction': -1,
                    'probability': -1,
                    'risk_level': 'error',
                    'risk_color': 'text-gray-600',
                    'error': str(e)
                }
        
        # Create visualization
        plot_url = create_prediction_plot(predictions)
        
        # Generate recommendations based on average probability
        avg_probability = np.mean([pred['probability'] for pred in predictions.values() if pred['probability'] != -1])
        recommendations = generate_recommendations(avg_probability, form_data)
        
        # Determine overall risk
        overall_risk, overall_color = get_risk_level(avg_probability)
        
        response = {
            'success': True,
            'predictions': predictions,
            'visualization': plot_url,
            'recommendations': recommendations,
            'overall_risk': overall_risk,
            'overall_color': overall_color,
            'average_probability': avg_probability
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/model_info')
def model_info():
    """Provide information about available models"""
    model_info = {}
    for name in models.keys():
        # You can add more model-specific information here
        model_info[name] = {
            'type': name,
            'description': f'{name} classifier for heart disease prediction'
        }
    return jsonify(model_info)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)