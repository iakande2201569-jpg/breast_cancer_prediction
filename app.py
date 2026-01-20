from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load the saved model
model_path = os.path.join('model', 'breast_cancer_model.pkl')
model = joblib.load(model_path)

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    if request.method == 'POST':
        try:
            # Collect input from form
            data = {
                'radius_mean': [float(request.form['radius_mean'])],
                'texture_mean': [float(request.form['texture_mean'])],
                'perimeter_mean': [float(request.form['perimeter_mean'])],
                'area_mean': [float(request.form['area_mean'])],
                'smoothness_mean': [float(request.form['smoothness_mean'])]
            }
            
            df_input = pd.DataFrame(data)
            prediction = model.predict(df_input)[0]
            
            # Map back to labels
            result = "Malignant" if prediction == 1 else "Benign"
        except Exception as e:
            result = f"Error: {str(e)}"

    return render_template('index.html', prediction=result)

if __name__ == "__main__":
    app.run(debug=True)