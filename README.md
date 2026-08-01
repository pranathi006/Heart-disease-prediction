# Heart-disease-app.py
from flask import Flask, render_template, request, redirect
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user

import numpy as np
import pickle
from tensorflow.keras.models import load_model

app = Flask(__name__)
app.config['SECRET_KEY'] = 'secret123'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'

db = SQLAlchemy(app)

login_manager = LoginManager()
login_manager.init_app(app)

# Load model
model = load_model("heart_model.h5")
scaler = pickle.load(open("scaler.pkl", "rb"))

# ================= DATABASE =================

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100))
    password = db.Column(db.String(100))

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer)
    
    age = db.Column(db.Float)
    sex = db.Column(db.Integer)
    cp = db.Column(db.Integer)
    trestbps = db.Column(db.Float)
    chol = db.Column(db.Float)
    fbs = db.Column(db.Integer)
    restecg = db.Column(db.Integer)
    thalach = db.Column(db.Float)
    exang = db.Column(db.Integer)
    oldpeak = db.Column(db.Float)
    slope = db.Column(db.Integer)
    ca = db.Column(db.Integer)
    thal = db.Column(db.Integer)

    result = db.Column(db.String(50))
    probability = db.Column(db.Float)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# ================= ROUTES =================

@app.route('/', methods=['GET','POST'])
def login():
    if request.method == 'POST':
        user = User.query.filter_by(
            username=request.form['username'],
            password=request.form['password']
        ).first()

        if user:
            login_user(user)
            return redirect('/dashboard')

    return render_template('login.html')
       
@app.route('/register', methods=['GET','POST'])
def register():
    if request.method == 'POST':
        new_user = User(
            username=request.form['username'],
            password=request.form['password']
        )
        db.session.add(new_user)
        db.session.commit()
        return redirect('/')

    return render_template('register.html')

@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html')

@app.route('/predict_page')
@login_required
def predict_page():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    data = [float(x) for x in request.form.values()]
    scaled = scaler.transform([data])
    prob = model.predict(scaled)[0][0]
    result = "Heart Disease" if prob > 0.5 else "No Heart Disease"
    
    print("Saving prediction:", result, prob)

    # Save history
    new_pred = Prediction(
        user_id=current_user.id,
        
        age=data[0],
        sex=data[1],
        cp=data[2],
        trestbps=data[3],
        chol=data[4],
        fbs=data[5],
        restecg=data[6],
        thalach=data[7],
        exang=data[8],
        oldpeak=data[9],
        slope=data[10],
        ca=data[11],
        thal=data[12],

        result=result,
        probability=prob 
    )
    db.session.add(new_pred)
    db.session.commit()

    return render_template('result.html',
                           result=result,
                           probability=round(prob*100,2))

@app.route('/history')
@login_required
def history():
    data = Prediction.query.filter_by(user_id=current_user.id).all()
    return render_template('history.html', data=data)

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect('/')

# ================= RUN =================
if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)

DL model code-Deep Neural Network
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ===============================
# 1. LOAD & PREPROCESS DATA
# ===============================

# Load dataset (heart.csv must be in same folder)
data = pd.read_csv('heart.csv')
print("Original Shape:", data.shape)
print("Columns:", data.columns)

# Replace missing values
data.replace('?', np.nan, inplace=True)
data = data.dropna()
print("After Removing Missing Values:", data.shape)

# Convert target to binary
data['target'] = (data['target'] > 0).astype(int)

# Split features and target
X = data.drop('target', axis=1)
y = data['target']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split into train and test
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)


# ===============================
# 2. BUILD THE MODEL
# ===============================

model = Sequential()
model.add(Dense(64, activation='relu', input_shape=(X_scaled.shape[1],)))
model.add(Dropout(0.5))

model.add(Dense(32, activation='relu'))
model.add(Dropout(0.3))

model.add(Dense(16, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# ===============================
# 3. TRAIN MODEL WITH EARLY STOPPING
# ===============================

early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

# ===============================
# Plot Accuracy & Loss
# ===============================

plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title("Accuracy Over Epochs")
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title("Loss Over Epochs")
plt.legend()

plt.show()

# ===============================
# 4. MODEL EVALUATION
# ===============================

y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_prob)

print("\n===== MODEL PERFORMANCE =====")
print(f"Accuracy:   {accuracy:.3f}")
print(f"Precision:  {precision:.3f}")
print(f"Recall:     {recall:.3f}")
print(f"F1 Score:   {f1:.3f}")
print(f"ROC AUC:    {roc_auc:.3f}")

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
# ================================
#  PREDICT DIRECT OUTPUT (0 or 1)
# ================================

# Example input for prediction
# Replace these numbers with real patient data
new_patient = [[63, 1, 3, 145, 233, 1, 2, 150, 0, 2.3, 0, 0, 1]]

# Scale using the same scaler used for training
new_patient_scaled = scaler.transform(new_patient)

# Predict probability
prob = model.predict(new_patient_scaled)

# Convert probability to 0 or 1
prediction = int(prob > 0.5)

print("Prediction (0 = No Heart Disease, 1 = Heart Disease):", prediction)
import pickle

# Save model and scaler
model.save("heart_model.h5")
pickle.dump(scaler, open("scaler.pkl", "wb"))

Heart.csv Dataset
age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal,target
63,1,1,145,233,1,2,150,0,2.3,3,0,1,0
67,1,4,160,286,0,2,108,1,1.5,2,3,0,1
67,1,4,120,229,0,2,129,1,2.6,2,2,2,1
37,1,3,130,250,0,0,187,0,3.5,3,0,0,0
41,0,2,130,204,0,2,172,0,1.4,1,0,0,0
56,1,2,120,236,0,0,178,0,0.8,1,0,0,0
62,0,4,140,268,0,2,160,0,3.6,3,2,0,1
57,0,4,120,354,0,0,163,1,0.6,1,0,0,0
63,1,4,130,254,0,2,147,0,1.4,2,1,2,1
53,1,4,140,203,1,2,155,1,3.1,3,0,2,1
57,1,4,140,192,0,0,148,0,0.4,2,0,1,0
56,0,2,140,294,0,2,153,0,1.3,2,0,0,0
56,1,3,130,256,1,2,142,1,0.6,2,1,1,1
44,1,2,120,263,0,0,173,0,0.0,1,0,2,0
52,1,3,172,199,1,0,162,0,0.5,1,0,2,0
57,1,3,150,168,0,0,174,0,1.6,1,0,0,0
48,1,2,110,229,0,0,168,0,1.0,3,0,2,1
54,1,4,140,239,0,0,160,0,1.2,1,0,0,0
48,0,3,130,275,0,0,139,0,0.2,1,0,0,0
49,1,2,130,266,0,0,171,0,0.6,1,0,0,0
64,1,1,110,211,0,2,144,1,1.8,2,0,0,0
58,0,1,150,283,1,2,162,0,1.0,1,0,0,0
58,1,2,120,284,0,2,160,0,1.8,2,0,0,1
58,1,3,132,224,0,2,173,0,3.2,1,2,2,1
60,1,4,130,206,0,2,132,1,2.4,2,2,2,1
50,0,3,120,219,0,0,158,0,1.6,2,0,0,0
58,0,3,120,340,0,0,172,0,0.0,1,0,0,0
66,0,1,150,226,0,0,114,0,2.6,3,0,0,0
43,1,4,150,247,0,0,171,0,1.5,1,0,0,0
40,1,4,110,167,0,2,114,1,2.0,2,0,2,1
69,0,1,140,239,0,0,151,0,1.8,1,2,0,0
60,1,4,117,230,1,0,160,1,1.4,1,2,2,1
64,1,3,140,335,0,0,158,0,0.0,1,0,0,1
59,1,4,135,234,0,0,161,0,0.5,2,0,2,0
44,1,3,130,233,0,0,179,1,0.4,1,0,0,0
42,1,4,140,226,0,0,178,0,0.0,1,0,0,0
43,1,4,120,177,0,2,120,1,2.5,2,0,2,1
57,1,4,150,276,0,2,112,1,0.6,2,1,1,1
55,1,4,132,353,0,0,132,1,1.2,2,1,2,1
61,1,3,150,243,1,0,137,1,1.0,2,0,0,0
65,0,4,150,225,0,2,114,0,1.0,2,3,2,1
40,1,1,140,199,0,0,178,1,1.4,1,0,2,0
71,0,2,160,302,0,0,162,0,0.4,1,2,0,0
59,1,3,150,212,1,0,157,0,1.6,1,0,0,0
61,0,4,130,330,0,2,169,0,0.0,1,0,0,1
58,1,3,112,230,0,2,165,0,2.5,2,1,2,1
51,1,3,110,175,0,0,123,0,0.6,1,0,0,0
50,1,4,150,243,0,2,128,0,2.6,2,0,2,1
65,0,3,140,417,1,2,157,0,0.8,1,1,0,0
53,1,3,130,197,1,2,152,0,1.2,3,0,0,0
41,0,2,105,198,0,0,168,0,0.0,1,1,0,0
65,1,4,120,177,0,0,140,0,0.4,1,0,2,0
44,1,4,112,290,0,2,153,0,0.0,1,1,0,1
44,1,2,130,219,0,2,188,0,0.0,1,0,0,0
60,1,4,130,253,0,0,144,1,1.4,1,1,2,1
54,1,4,124,266,0,2,109,1,2.2,2,1,2,1
50,1,3,140,233,0,0,163,0,0.6,2,1,2,1
41,1,4,110,172,0,2,158,0,0.0,1,0,2,1
54,1,3,125,273,0,2,152,0,0.5,3,1,0,0
51,1,1,125,213,0,2,125,1,1.4,1,1,0,0
51,0,4,130,305,0,0,142,1,1.2,2,0,2,1
46,0,3,142,177,0,2,160,1,1.4,3,0,0,0
58,1,4,128,216,0,2,131,1,2.2,2,3,2,1
54,0,3,135,304,1,0,170,0,0.0,1,0,0,0
54,1,4,120,188,0,0,113,0,1.4,2,1,2,1
60,1,4,145,282,0,2,142,1,2.8,2,2,2,1
60,1,3,140,185,0,2,155,0,3.0,2,0,0,1
54,1,3,150,232,0,2,165,0,1.6,1,0,2,0
59,1,4,170,326,0,2,140,1,3.4,3,0,2,1
46,1,3,150,231,0,0,147,0,3.6,2,0,0,1
65,0,3,155,269,0,0,148,0,0.8,1,0,0,0
67,1,4,125,254,1,0,163,0,0.2,2,2,2,1
62,1,4,120,267,0,0,99,1,1.8,2,2,2,1
65,1,4,110,248,0,2,158,0,0.6,1,2,1,1
44,1,4,110,197,0,2,177,0,0.0,1,1,0,1
65,0,3,160,360,0,2,151,0,0.8,1,0,0,0
60,1,4,125,258,0,2,141,1,2.8,2,1,2,1
51,0,3,140,308,0,2,142,0,1.5,1,1,0,0
48,1,2,130,245,0,2,180,0,0.2,2,0,0,0
58,1,4,150,270,0,2,111,1,0.8,1,0,2,1
45,1,4,104,208,0,2,148,1,3.0,2,0,0,0
53,0,4,130,264,0,2,143,0,0.4,2,0,0,0
39,1,3,140,321,0,2,182,0,0.0,1,0,0,0
68,1,3,180,274,1,2,150,1,1.6,2,0,2,1
52,1,2,120,325,0,0,172,0,0.2,1,0,0,0
44,1,3,140,235,0,2,180,0,0.0,1,0,0,0
47,1,3,138,257,0,2,156,0,0.0,1,0,0,0
53,0,4,138,234,0,2,160,0,0.0,1,0,0,0
51,0,3,130,256,0,2,149,0,0.5,1,0,0,0
66,1,4,120,302,0,2,151,0,0.4,2,0,0,0
62,0,4,160,164,0,2,145,0,6.2,3,3,2,1
62,1,3,130,231,0,0,146,0,1.8,2,3,2,0
44,0,3,108,141,0,0,175,0,0.6,2,0,0,0
63,0,3,135,252,0,2,172,0,0.0,1,0,0,0
52,1,4,128,255,0,0,161,1,0.0,1,1,2,1
59,1,4,110,239,0,2,142,1,1.2,2,1,2,1
60,0,4,150,258,0,2,157,0,2.6,2,2,2,1
52,1,2,134,201,0,0,158,0,0.8,1,1,0,0
48,1,4,122,222,0,2,186,0,0.0,1,0,0,0
45,1,4,115,260,0,2,185,0,0.0,1,0,0,0
34,1,1,118,182,0,2,174,0,0.0,1,0,0,0
57,0,4,128,303,0,2,159,0,0.0,1,1,0,0
71,0,3,110,265,1,2,130,0,0.0,1,1,0,0
49,1,3,120,188,0,0,139,0,2.0,2,3,2,1
54,1,2,108,309,0,0,156,0,0.0,1,0,2,0
59,1,4,140,177,0,0,162,1,0.0,1,1,2,1
57,1,3,128,229,0,2,150,0,0.4,2,1,2,1
61,1,4,120,260,0,0,140,1,3.6,2,1,2,1
39,1,4,118,219,0,0,140,0,1.2,2,0,2,1
61,0,4,145,307,0,2,146,1,1.0,2,0,2,1
56,1,4,125,249,1,2,144,1,1.2,2,1,0,1
52,1,1,118,186,0,2,190,0,0.0,2,0,1,0
43,0,4,132,341,1,2,136,1,3.0,2,0,2,1
62,0,3,130,263,0,0,97,0,1.2,2,1,2,1
41,1,2,135,203,0,0,132,0,0.0,2,0,1,0
58,1,3,140,211,1,2,165,0,0.0,1,0,0,0
35,0,4,138,183,0,0,182,0,1.4,1,0,0,0
63,1,4,130,330,1,2,132,1,1.8,1,3,2,1
65,1,4,135,254,0,2,127,0,2.8,2,1,2,1
48,1,4,130,256,1,2,150,1,0.0,1,2,2,1
63,0,4,150,407,0,2,154,0,4.0,2,3,2,1
51,1,3,100,222,0,0,143,1,1.2,2,0,0,0
55,1,4,140,217,0,0,111,1,5.6,3,0,2,1
65,1,1,138,282,1,2,174,0,1.4,2,1,0,1
45,0,2,130,234,0,2,175,0,0.6,2,0,0,0
56,0,4,200,288,1,2,133,1,4.0,3,2,2,1
54,1,4,110,239,0,0,126,1,2.8,2,1,2,1
44,1,2,120,220,0,0,170,0,0.0,1,0,0,0
62,0,4,124,209,0,0,163,0,0.0,1,0,0,0
54,1,3,120,258,0,2,147,0,0.4,2,0,2,0
51,1,3,94,227,0,0,154,1,0.0,1,1,2,0
29,1,2,130,204,0,2,202,0,0.0,1,0,0,0
51,1,4,140,261,0,2,186,1,0.0,1,0,0,0
43,0,3,122,213,0,0,165,0,0.2,2,0,0,0
55,0,2,135,250,0,2,161,0,1.4,2,0,0,0
70,1,4,145,174,0,0,125,1,2.6,3,0,2,1
62,1,2,120,281,0,2,103,0,1.4,2,1,2,1
35,1,4,120,198,0,0,130,1,1.6,2,0,2,1
51,1,3,125,245,1,2,166,0,2.4,2,0,0,0
59,1,2,140,221,0,0,164,1,0.0,1,0,0,0
59,1,1,170,288,0,2,159,0,0.2,2,0,2,1
52,1,2,128,205,1,0,184,0,0.0,1,0,0,0
64,1,3,125,309,0,0,131,1,1.8,2,0,2,1
58,1,3,105,240,0,2,154,1,0.6,2,0,2,0
47,1,3,108,243,0,0,152,0,0.0,1,0,0,1
57,1,4,165,289,1,2,124,0,1.0,2,3,2,1
41,1,3,112,250,0,0,179,0,0.0,1,0,0,0
45,1,2,128,308,0,2,170,0,0.0,1,0,0,0
60,0,3,102,318,0,0,160,0,0.0,1,1,0,0
52,1,1,152,298,1,0,178,0,1.2,2,0,2,0
42,0,4,102,265,0,2,122,0,0.6,2,0,0,0
67,0,3,115,564,0,2,160,0,1.6,2,0,2,0
55,1,4,160,289,0,2,145,1,0.8,2,1,2,1
64,1,4,120,246,0,2,96,1,2.2,3,1,0,1
70,1,4,130,322,0,2,109,0,2.4,2,3,0,1
51,1,4,140,299,0,0,173,1,1.6,1,0,2,1
58,1,4,125,300,0,2,171,0,0.0,1,2,2,1
60,1,4,140,293,0,2,170,0,1.2,2,2,2,1
68,1,3,118,277,0,0,151,0,1.0,1,1,2,0
46,1,2,101,197,1,0,156,0,0.0,1,0,2,0
77,1,4,125,304,0,2,162,1,0.0,1,3,0,1
54,0,3,110,214,0,0,158,0,1.6,2,0,0,0
58,0,4,100,248,0,2,122,0,1.0,2,0,0,0
48,1,3,124,255,1,0,175,0,0.0,1,2,0,0
57,1,4,132,207,0,0,168,1,0.0,1,0,2,0
54,0,2,132,288,1,2,159,1,0.0,1,1,0,0
35,1,4,126,282,0,2,156,1,0.0,1,0,2,1
45,0,2,112,160,0,0,138,0,0.0,2,0,0,0
70,1,3,160,269,0,0,112,1,2.9,2,1,2,1
53,1,4,142,226,0,2,111,1,0.0,1,0,2,0
59,0,4,174,249,0,0,143,1,0.0,2,0,0,1
62,0,4,140,394,0,2,157,0,1.2,2,0,0,0
64,1,4,145,212,0,2,132,0,2.0,2,2,1,1
57,1,4,152,274,0,0,88,1,1.2,2,1,2,1
52,1,4,108,233,1,0,147,0,0.1,1,3,2,0
56,1,4,132,184,0,2,105,1,2.1,2,1,1,1
43,1,3,130,315,0,0,162,0,1.9,1,1,0,0
53,1,3,130,246,1,2,173,0,0.0,1,3,0,0
48,1,4,124,274,0,2,166,0,0.5,2,0,2,1
56,0,4,134,409,0,2,150,1,1.9,2,2,2,1
42,1,1,148,244,0,2,178,0,0.8,1,2,0,0
59,1,1,178,270,0,2,145,0,4.2,3,0,2,0
60,0,4,158,305,0,2,161,0,0.0,1,0,0,1
63,0,2,140,195,0,0,179,0,0.0,1,2,0,0
42,1,3,120,240,1,0,194,0,0.8,3,0,2,0
66,1,2,160,246,0,0,120,1,0.0,2,3,1,1
54,1,2,192,283,0,2,195,0,0.0,1,1,2,1
69,1,3,140,254,0,2,146,0,2.0,2,3,2,1
50,1,3,129,196,0,0,163,0,0.0,1,0,0,0
51,1,4,140,298,0,0,122,1,4.2,2,3,2,1
62,0,4,138,294,1,0,106,0,1.9,2,3,0,1
68,0,3,120,211,0,2,115,0,1.5,2,0,0,0
67,1,4,100,299,0,2,125,1,0.9,2,2,0,1
69,1,1,160,234,1,2,131,0,0.1,2,1,0,0
45,0,4,138,236,0,2,152,1,0.2,2,0,0,0
50,0,2,120,244,0,0,162,0,1.1,1,0,0,0
59,1,1,160,273,0,2,125,0,0.0,1,0,0,1
50,0,4,110,254,0,2,159,0,0.0,1,0,0,0
64,0,4,180,325,0,0,154,1,0.0,1,0,0,0
57,1,3,150,126,1,0,173,0,0.2,1,1,2,0
64,0,3,140,313,0,0,133,0,0.2,1,0,2,0
43,1,4,110,211,0,0,161,0,0.0,1,0,2,0
45,1,4,142,309,0,2,147,1,0.0,2,3,2,1
58,1,4,128,259,0,2,130,1,3.0,2,2,2,1
50,1,4,144,200,0,2,126,1,0.9,2,0,2,1
55,1,2,130,262,0,0,155,0,0.0,1,0,0,0
62,0,4,150,244,0,0,154,1,1.4,2,0,0,1
37,0,3,120,215,0,0,170,0,0.0,1,0,0,0
38,1,1,120,231,0,0,182,1,3.8,2,0,2,1
41,1,3,130,214,0,2,168,0,2.0,2,0,0,0
66,0,4,178,228,1,0,165,1,1.0,2,2,2,1
52,1,4,112,230,0,0,160,0,0.0,1,1,0,1
56,1,1,120,193,0,2,162,0,1.9,2,0,2,0
46,0,2,105,204,0,0,172,0,0.0,1,0,0,0
46,0,4,138,243,0,2,152,1,0.0,2,0,0,0
64,0,4,130,303,0,0,122,0,2.0,2,2,0,0
59,1,4,138,271,0,2,182,0,0.0,1,0,0,0
41,0,3,112,268,0,2,172,1,0.0,1,0,0,0
54,0,3,108,267,0,2,167,0,0.0,1,0,0,0
39,0,3,94,199,0,0,179,0,0.0,1,0,0,0
53,1,4,123,282,0,0,95,1,2.0,2,2,2,1
63,0,4,108,269,0,0,169,1,1.8,2,2,0,1
34,0,2,118,210,0,0,192,0,0.7,1,0,0,0
47,1,4,112,204,0,0,143,0,0.1,1,0,0,0
67,0,3,152,277,0,0,172,0,0.0,1,1,0,0
54,1,4,110,206,0,2,108,1,0.0,2,1,0,1
66,1,4,112,212,0,2,132,1,0.1,1,1,0,1
52,0,3,136,196,0,2,169,0,0.1,2,0,0,0
55,0,4,180,327,0,1,117,1,3.4,2,0,0,1
49,1,3,118,149,0,2,126,0,0.8,1,3,0,1
74,0,2,120,269,0,2,121,1,0.2,1,1,0,0
54,0,3,160,201,0,0,163,0,0.0,1,1,0,0
54,1,4,122,286,0,2,116,1,3.2,2,2,0,1
56,1,4,130,283,1,2,103,1,1.6,3,0,2,1
46,1,4,120,249,0,2,144,0,0.8,1,0,2,1
49,0,2,134,271,0,0,162,0,0.0,2,0,0,0
42,1,2,120,295,0,0,162,0,0.0,1,0,0,0
41,1,2,110,235,0,0,153,0,0.0,1,0,0,0
41,0,2,126,306,0,0,163,0,0.0,1,0,0,0
49,0,4,130,269,0,0,163,0,0.0,1,0,0,0
61,1,1,134,234,0,0,145,0,2.6,2,2,0,1
60,0,3,120,178,1,0,96,0,0.0,1,0,0,0
67,1,4,120,237,0,0,71,0,1.0,2,0,0,1
58,1,4,100,234,0,0,156,0,0.1,1,1,2,1
47,1,4,110,275,0,2,118,1,1.0,2,1,0,1
52,1,4,125,212,0,0,168,0,1.0,1,2,2,1
62,1,2,128,208,1,2,140,0,0.0,1,0,0,0
57,1,4,110,201,0,0,126,1,1.5,2,0,1,0
58,1,4,146,218,0,0,105,0,2.0,2,1,2,1
64,1,4,128,263,0,0,105,1,0.2,2,1,2,0
51,0,3,120,295,0,2,157,0,0.6,1,0,0,0
43,1,4,115,303,0,0,181,0,1.2,2,0,0,0
42,0,3,120,209,0,0,173,0,0.0,2,0,0,0
67,0,4,106,223,0,0,142,0,0.3,1,2,0,0
76,0,3,140,197,0,1,116,0,1.1,2,0,0,0
70,1,2,156,245,0,2,143,0,0.0,1,0,0,0
57,1,2,124,261,0,0,141,0,0.3,1,0,2,1
44,0,3,118,242,0,0,149,0,0.3,2,1,0,0
58,0,2,136,319,1,2,152,0,0.0,1,2,0,1
60,0,1,150,240,0,0,171,0,0.9,1,0,0,0
44,1,3,120,226,0,0,169,0,0.0,1,0,0,0
61,1,4,138,166,0,2,125,1,3.6,2,1,0,1
42,1,4,136,315,0,0,125,1,1.8,2,0,1,1
59,1,3,126,218,1,0,134,0,2.2,2,1,1,1
40,1,4,152,223,0,0,181,0,0.0,1,0,2,1
42,1,3,130,180,0,0,150,0,0.0,1,0,0,0
61,1,4,140,207,0,2,138,1,1.9,1,1,2,1
66,1,4,160,228,0,2,138,0,2.3,1,0,1,0
46,1,4,140,311,0,0,120,1,1.8,2,2,2,1
71,0,4,112,149,0,0,125,0,1.6,2,0,0,0
59,1,1,134,204,0,0,162,0,0.8,1,2,0,1
64,1,1,170,227,0,2,155,0,0.6,2,0,2,0
66,0,3,146,278,0,2,152,0,0.0,2,1,0,0
39,0,3,138,220,0,0,152,0,0.0,2,0,0,0
57,1,2,154,232,0,2,164,0,0.0,1,1,0,1
58,0,4,130,197,0,0,131,0,0.6,2,0,0,0
57,1,4,110,335,0,0,143,1,3.0,2,1,2,1
47,1,3,130,253,0,0,179,0,0.0,1,0,0,0
55,0,4,128,205,0,1,130,1,2.0,2,1,2,1
35,1,2,122,192,0,0,174,0,0.0,1,0,0,0
61,1,4,148,203,0,0,161,0,0.0,1,1,2,1
58,1,4,114,318,0,1,140,0,4.4,3,3,1,1
58,0,4,170,225,1,2,146,1,2.8,2,2,1,1
56,1,2,130,221,0,2,163,0,0.0,1,0,2,0
56,1,2,120,240,0,0,169,0,0.0,3,0,0,0
67,1,3,152,212,0,2,150,0,0.8,2,0,2,1
55,0,2,132,342,0,0,166,0,1.2,1,0,0,0
44,1,4,120,169,0,0,144,1,2.8,3,0,1,1
63,1,4,140,187,0,2,144,1,4.0,1,2,2,1
63,0,4,124,197,0,0,136,1,0.0,2,0,0,1
41,1,2,120,157,0,0,182,0,0.0,1,0,0,0
59,1,4,164,176,1,2,90,0,1.0,2,2,1,1
57,0,4,140,241,0,0,123,1,0.2,2,0,2,1
45,1,1,110,264,0,0,132,0,1.2,2,0,2,1
68,1,4,144,193,1,0,141,0,3.4,2,2,2,1
57,1,4,130,131,0,0,115,1,1.2,2,1,2,1
57,0,2,130,236,0,2,174,0,0.0,2,1,0,1

Register.html
DOCTYPE html>
<html>
<head>
    <title>Register</title>
    <style>
        body {
            font-family: Arial;
            background: linear-gradient(to right, #43cea2, #185a9d);
            display: flex;
            justify-content: center;
            align-items: center;
            height: 100vh;
        }

        .box {
            background: white;
            padding: 30px;
            width: 320px;
            border-radius: 15px;
            box-shadow: 0px 0px 20px rgba(0,0,0,0.2);
            text-align: center;
        }

        h2 {
            margin-bottom: 20px;
            color: #333;
        }

        input {
            width: 90%;
            padding: 10px;
            margin: 10px 0;
            border-radius: 5px;
            border: 1px solid #ccc;
        }

        button {
            width: 95%;
            padding: 10px;
            background: #43cea2;
            color: white;
            border: none;
            border-radius: 5px;
            cursor: pointer;
        }

        button:hover {
            background: #2bbbad;
        }

        a {
            display: block;
            margin-top: 10px;
            color: #185a9d;
            text-decoration: none;
        }
    </style>
</head>

<body>

<div class="box">
    <h2>ð Register</h2>

    <form method="POST">
        <input type="text" name="username" placeholder="Create Username" required>
        <input type="password" name="password" placeholder="Create Password" required>
        <button type="submit">Register</button>
    </form>

    <a href="/login">Already have an account? Login</a>
</div>

</body>
</html>

login page
DOCTYPE html>
<html>
<head>
    <title>Login</title>
    <style>
        body {
            font-family: Arial;
            background: linear-gradient(to right, #667eea, #764ba2);
            display: flex;
            justify-content: center;
            align-items: center;
            height: 100vh;
        }

        .box {
            background: white;
            padding: 30px;
            width: 320px;
            border-radius: 15px;
            box-shadow: 0px 0px 20px rgba(0,0,0,0.2);
            text-align: center;
        }

        h2 {
            margin-bottom: 20px;
            color: #333;
        }

        input {
            width: 90%;
            padding: 10px;
            margin: 10px 0;
            border-radius: 5px;
            border: 1px solid #ccc;
        }

        button {
            width: 95%;
            padding: 10px;
            background: #667eea;
            color: white;
            border: none;
            border-radius: 5px;
            cursor: pointer;
        }

        button:hover {
            background: #5a67d8;
        }

        a {
            display: block;
            margin-top: 10px;
            color: #667eea;
            text-decoration: none;
        }
    </style>
</head>

<body>

<div class="box">
    <h2>ð Login</h2>

    <form method="POST">
        <input type="text" name="username" placeholder="Enter Username" required>
        <input type="password" name="password" placeholder="Enter Password" required>
        <button type="submit">Login</button>
    </form>

    <a href="/register">Don't have an account? Register</a>
</div>

</body>
</html>

Dashboard
DOCTYPE html>
<html>
<head>
    <title>Dashboard</title>
    <style>
        body {
            font-family: Arial;
            background: linear-gradient(to right, #36d1dc, #5b86e5);
            text-align: center;
        }

        .container {
            margin-top: 100px;
        }

        h1 {
            color: white;
        }

        .card {
            background: white;
            width: 300px;
            margin: auto;
            padding: 20px;
            border-radius: 15px;
            box-shadow: 0px 0px 15px rgba(0,0,0,0.2);
        }

        a {
            display: block;
            margin: 15px;
            padding: 10px;
            background: #5b86e5;
            color: white;
            text-decoration: none;
            border-radius: 5px;
        }

        a:hover {
            background: #3b6cd4;
        }
    </style>
</head>

<body>

<div class="container">
    <h1>ð¥ Welcome to CardioPredict</h1>

    <div class="card">
        <a href="/predict_page">â¤ï¸ New Prediction</a>
        <a href="/history">ð View History</a>
        <a href="/logout">ðª Logout</a>
    </div>
</div>

</body>
</html>

Index
DOCTYPE html>
<html>
<head>
    <title>Heart Disease Predictor</title>
    <style>
        body {
            font-family: Arial;
            background: linear-gradient(to right, #4facfe, #00f2fe);
            text-align: center;
        }

        .container {
            background: white;
            width: 400px;
            margin: auto;
            margin-top: 40px;
            padding: 20px;
            border-radius: 15px;
            box-shadow: 0px 0px 15px rgba(0,0,0,0.2);
        }

        h2 {
            color: #333;
        }

        input, select {
            width: 90%;
            padding: 8px;
            margin: 8px;
            border-radius: 5px;
            border: 1px solid #ccc;
        }

        button {
            background: #4facfe;
            color: white;
            padding: 10px;
            border: none;
            border-radius: 5px;
            width: 95%;
            cursor: pointer;
        }

        button:hover {
            background: #00c6ff;
        }

        .result {
            font-size: 18px;
            margin-top: 15px;
            color: green;
        }

        .logout {
            margin-top: 10px;
            display: inline-block;
            color: red;
            text-decoration: none;
        }
    </style>
</head>

<body>

<div class="container">
    <h2>â¤ï¸ Heart Disease Prediction</h2>

    <form action="/predict" method="POST">

        <input type="number" name="age" placeholder="Age (years)" required>

        <select name="sex">
            <option value="">Select Gender</option>
            <option value="1">Male</option>
            <option value="0">Female</option>
        </select>

        <select name="cp">
            <option value="">Chest Pain Type</option>
            <option value="0">Typical Angina</option>
            <option value="1">Atypical Angina</option>
            <option value="2">Non-anginal Pain</option>
            <option value="3">Asymptomatic</option>
        </select>

        <input type="number" name="trestbps" placeholder="Resting Blood Pressure (mm Hg)">

        <input type="number" name="chol" placeholder="Cholesterol (mg/dl)">

        <select name="fbs">
            <option value="">Fasting Blood Sugar</option>
            <option value="1">Greater than 120 mg/dl</option>
            <option value="0">Less than 120 mg/dl</option>
        </select>

        <select name="restecg">
            <option value="">Resting ECG</option>
            <option value="0">Normal</option>
            <option value="1">ST-T abnormality</option>
            <option value="2">Left Ventricular Hypertrophy</option>
        </select>

        <input type="number" name="thalach" placeholder="Max Heart Rate">

        <select name="exang">
            <option value="">Exercise Induced Angina</option>
            <option value="1">Yes</option>
            <option value="0">No</option>
        </select>

        <input type="number" step="0.1" name="oldpeak" placeholder="Oldpeak (ST depression)">

        <select name="slope">
            <option value="">Slope</option>
            <option value="0">Upsloping</option>
            <option value="1">Flat</option>
            <option value="2">Downsloping</option>
        </select>

        <select name="ca">
            <option value="">Number of Major Vessels</option>
            <option value="0">0</option>
            <option value="1">1</option>
            <option value="2">2</option>
            <option value="3">3</option>
        </select>

        <select name="thal">
            <option value="">Thalassemia</option>
            <option value="1">Normal</option>
            <option value="2">Fixed Defect</option>
            <option value="3">Reversible Defect</option>
        </select>

        <button type="submit">Predict</button>
    </form>

    <div class="result">
        {{ prediction }}
    </div>

    <a href="/logout" class="logout">Logout</a>

</div>

</body>
</html>

Prediction result
DOCTYPE html>
<html>
<head>
    <title>Result</title>
    <style>
        body {
            font-family: Arial;
            background: linear-gradient(to right, #ff758c, #ff7eb3);
            text-align: center;
        }

        .box {
            background: white;
            width: 350px;
            margin: auto;
            margin-top: 100px;
            padding: 25px;
            border-radius: 15px;
            box-shadow: 0px 0px 15px rgba(0,0,0,0.2);
        }

        h2 {
            color: #333;
        }

        .safe {
            color: green;
            font-size: 20px;
        }

        .risk {
            color: red;
            font-size: 20px;
        }

        a {
            display: block;
            margin-top: 15px;
            text-decoration: none;
            color: #ff4d6d;
        }
    </style>
</head>

<body>

<div class="box">
    <h2>Prediction Result</h2>

    {% if prediction == 1 %}
        <p class="risk">â  High Risk of Heart Disease</p>
    {% else %}
        <p class="safe">â Low Risk of Heart Disease</p>
    {% endif %}

    <p>Probability: {{ probability }}%</p>

    <a href="/dashboard">Back</a>
</div>

</body>
</html>

History page
!DOCTYPE html>
<html>
<head>
    <title>History</title>
    <style>
        body {
            font-family: Arial;
            background: linear-gradient(to right, #11998e, #38ef7d);
            text-align: center;
        }

        .container {
            margin-top: 40px;
        }

        table {
            margin: auto;
            border-collapse: collapse;
            width: 80%;
            background: white;
            border-radius: 10px;
            overflow: hidden;
        }

        th, td {
            padding: 10px;
            border-bottom: 1px solid #ddd;
        }

        th {
            background: #11998e;
            color: white;
        }

        a {
            display: block;
            margin: 15px;
            color: white;
            text-decoration: none;
        }
    </style>
</head>

<body>

<div class="container">
    <h2>ð Prediction History</h2>

    <table>
        <tr>
            <th>ID</th>
            <th>Result</th>
            <th>Probability (%)</th>
        </tr>

        {% for r in data %}
        <tr>
            <td>{{ r.id }}</td>
            <td>{{ r.result }}</td>
            <td>{{ (r.probability * 100) | round(2) }}%</td>
        </tr>
        {% endfor %}
    </table>

    <a href="/dashboard">ð Back</a>
</div>

</body>
</html>

