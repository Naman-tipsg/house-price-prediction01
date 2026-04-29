from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("house_price_model.pkl")

@app.route('/')
def home():
    return render_template("index.html") 

@app.route('/predict', methods=['POST'])
def predict():
    try:
        MedInc = float(request.form['MedInc'])
        HouseAge = float(request.form['HouseAge'])
        AveRooms = float(request.form['AveRooms'])
        AveBedrms = float(request.form['AveBedrms'])
        Population = float(request.form['Population'])
        AveOccup = float(request.form['AveOccup'])
        Latitude = float(request.form['Latitude'])
        Longitude = float(request.form['Longitude'])

        features = np.array([[MedInc, HouseAge, AveRooms, AveBedrms,
                              Population, AveOccup, Latitude, Longitude]])

        prediction = model.predict(features)[0]

        return render_template("index.html",
                               prediction_text=f"Predicted Price: {round(prediction, 2)} ($100k units)")
    except:
        return render_template("index.html", prediction_text="Error in input!")

if __name__ == "__main__":
    app.run(debug=True)







#     from flask import Flask, render_template, request
# import numpy as np
# import joblib

# app = Flask(__name__)

# # Load trained model
# model = joblib.load("house_price_model.pkl")

# @app.route('/')
# def home():
#     return render_template("index.html")

# @app.route('/predict', methods=['POST'])
# def predict():
#     try:
#         MedInc = float(request.form['MedInc'])
#         HouseAge = float(request.form['HouseAge'])
#         AveRooms = float(request.form['AveRooms'])
#         AveBedrms = float(request.form['AveBedrms'])
#         Population = float(request.form['Population'])
#         AveOccup = float(request.form['AveOccup'])
#         Latitude = float(request.form['Latitude'])
#         Longitude = float(request.form['Longitude'])

#         features = np.array([[MedInc, HouseAge, AveRooms, AveBedrms,
#                               Population, AveOccup, Latitude, Longitude]])

#         prediction = model.predict(features)[0]

#         return render_template("index.html",
#                                prediction_text=f"Predicted Price: {round(prediction, 2)} ($100k units)")
#     except:
#         return render_template("index.html", prediction_text="Error in input!")

# if __name__ == "__main__":
#     app.run(debug=True)