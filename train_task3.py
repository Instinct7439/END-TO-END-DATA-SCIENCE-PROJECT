import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# 1. Load the dataset directly from an online source
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
names = ['preg', 'plas', 'pres', 'skin', 'test', 'mass', 'pedi', 'age', 'class']
df = pd.read_csv(url, names=names)

# 2. Extract Features (X) and Target (y)
X = df.drop('class', axis=1)
y = df['class']

# 3. Train the model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# 4. LOAD/SAVE: We must save the model as a file for deployment
# This creates a 'diabetes_model.pkl' file in your folder
with open('diabetes_model.pkl', 'wb') as file:
    pickle.dump(model, file)

print("✅ Step 1 Complete: Model trained and saved as 'diabetes_model.pkl'!")