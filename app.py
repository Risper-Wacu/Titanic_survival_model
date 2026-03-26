from flask import Flask, request, jsonify,render_template
import joblib
import numpy as np
import os

app = Flask(__name__)

#loading the model
model = joblib.load('titanic_model.pkl') #rb means read binary

with open(os.path.join(os.path.dirname(__file__), 'titanic_model.pkl'), 'rb') as f:
    model = joblib.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        #form for user_input
        pclass = int(request.form.get('pclass'))
        sex = int(request.form.get('sex'))
        age = float(request.form.get('age'))
        sibsp = int(request.form.get('sibsp'))
        parch = int(request.form.get('parch'))
        fare = float(request.form.get('fare'))

        #creating a feature array for prediction
        features = np.array([[pclass, sex, age, sibsp, parch, fare]])

        #make a prediction
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0][1] #probability of survival.
        confidence = round(probability * 100,2)#confidence percentage

        # determine th result message
        if prediction == 1:
            prediction_text = 'survived'
            result_class = 'survived'

        else:
            prediction_text = 'Did not survive'
            result_class = 'not-survived'

        confidence_text = f'Confidence: {confidence:.2f}%'

        return render_template('index.html',
                               prediction_text = prediction_text,
                               confidence_text = confidence_text,
                               result_class = result_class)
    
    except Exception as e:
        return render_template('index.html', error_message=str(e))


if __name__ == '__main__':
    app.run(debug=True)