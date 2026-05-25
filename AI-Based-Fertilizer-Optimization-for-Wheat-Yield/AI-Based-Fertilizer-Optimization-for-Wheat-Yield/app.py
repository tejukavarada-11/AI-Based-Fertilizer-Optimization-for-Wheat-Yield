from flask import Flask, request, jsonify
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

data = pd.read_csv("dataset.csv")

X = data.drop("Fertilizer", axis=1)
y = data["Fertilizer"]

model = RandomForestClassifier()
model.fit(X, y)

@app.route('/predict', methods=['POST'])
def predict():
    input_data = request.json

    features = [[
        input_data['Nitrogen'],
        input_data['Phosphorus'],
        input_data['Potassium'],
        input_data['Temperature'],
        input_data['Humidity'],
        input_data['Rainfall']
    ]]

    prediction = model.predict(features)

    return jsonify({
        "Recommended Fertilizer": prediction[0]
    })

if __name__ == '__main__':
    app.run(debug=True)
