from flask import Flask, request, render_template
import pickle
import numpy as np

# Load the model
with open('diabetes_model.pkl', 'rb') as f:
    model = pickle.load(f)

app = Flask(__name__, template_folder='templates')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    glucose = float(request.form['glucose'])
    bmi = float(request.form['bmi'])
    age = float(request.form['age'])
    
    # Average values for missing features (based on Pima Indians dataset)
    pregnancies_avg = 3.8
    bloodpressure_avg = 69.1
    skinthickness_avg = 20.5
    insulin_avg = 79.8
    diabetespedigreefunction_avg = 0.47
    
    # Create the 8-element array
    features = [
        pregnancies_avg,
        glucose,
        bloodpressure_avg,
        skinthickness_avg,
        insulin_avg,
        bmi,
        diabetespedigreefunction_avg,
        age
    ]
    
    # Make prediction
    prediction = model.predict([features])
    
    # Determine result text
    if prediction[0] == 1:
        prediction_text = "Prediction: Diabetic"
    else:
        prediction_text = "Prediction: Not Diabetic"
    
    return render_template('index.html', prediction_text=prediction_text, glucose=glucose, bmi=bmi, age=age)

if __name__ == '__main__':
    app.run(debug=True)