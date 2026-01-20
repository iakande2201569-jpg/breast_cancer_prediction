import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib
import os

# 1. Load the dataset
# Ensure 'data.csv' is in your folder
df = pd.read_csv('data.csv')

# 2. Feature Selection (Select 5 input features)
features = ['radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean']
target = 'diagnosis'

X = df[features]
y = df[target]

# 3. Preprocessing
# Encode Target: M -> 1, B -> 0
le = LabelEncoder()
y = le.fit_transform(y) 

# Create Pipeline: Imputer -> Scaler -> Logistic Regression
# Scaling is mandatory for Logistic Regression
model = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression())
])

# 4. Train the Model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model.fit(X_train, y_train)

# 5. Evaluate
y_pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 6. Save Model
if not os.path.exists('model'):
    os.makedirs('model')
joblib.dump(model, 'model/breast_cancer_model.pkl')
print("Model saved to model/breast_cancer_model.pkl")