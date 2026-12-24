import pickle
import numpy as np
from flask import Flask, request, jsonify

#loading the saved model
with open('model.bin', 'rb') as f_in:
    w0, w = pickle.load(f_in)

# app name
app = Flask('Student_Grade_Predictor')

features = [
    'hours_studied',
    'previous_scores',
    'extracurricular_activities',
    'sleep_hours',
    'sample_question_papers_practiced'
]

# 
@app.route('/predict', methods=['POST'])

def predict():
    student = request.get_json()

    mapping = {'Yes': 1, 'No': 0}

    student['extracurricular_activities'] = mapping[student['extracurricular_activities']]

    x = np.array([student[col] for col in features], dtype=float)

    pred = float(w0 + np.dot(x, w))

    return jsonify({'performance_index': round(pred, 2)})

#
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=9696)