# import numpy as np 
# import pickle
# from flask import Flask, request, jsonify, render_template

# app = Flask(__name__)
# model = pickle.load(open('xgbmodel1.pkl','rb'))

# @app.route('/')
# def home():
#     return render_template('index.html')

# @app.route('/predict',methods=['POST'])
# def predict():
#     int_features = [int(x) for x in request.form.values()]
#     final_features = [np.array(int_features)]
#     prediction = model.predict(final_features)

#     output = prediction[0]

#     return render_template('index.html',prediction_text = 'Your diabetes result is {}'.format(output))

# @app.route('/predict_api',methods=['POST'])
# def predict_api():
#     data = request.get_json(force=True)
#     prediction = model.predict([np.array(list(data.values))])

#     output = prediction[0]
#     return jsonify(output)

# if __name__=="__main__":
#     app.run(debug=True)

from flask import Flask, request, render_template
from sklearn.preprocessing import OneHotEncoder
import joblib
from sklearn.impute import SimpleImputer
import numpy as np 

app = Flask(__name__)

scaler = joblib.load('scaler1.pkl')
smoteenn = joblib.load('smoteenn.pkl')
yval = joblib.load('yval.pkl')
model = joblib.load('xgbmodel1.pkl')

@app.route('/')
def index():
    return render_template('final.html')

@app.route('/predict', methods=['POST'])
def predict():
    cols = ['BMI','GenHlth','MentHlth','PhysHlth','Age','HighBP','HighChol','CholCheck','HeartProblem','DiffWalk','Sex','income','Teetotaler','Fruits_Vegetables']
    allvals = []
    for s in cols:
        val = request.form.get(s)
        allvals.append(val)
    nparr = np.array(allvals,dtype=float).reshape(1, -1)
    pred = model.predict(nparr)
    if pred==0:
        # return "Congrats! You don't seem to have Diabetics"
        return render_template('final.html',predicted_text1 = "Congrats you dont seem to have diabetes!")
    else:
        # return "We're sorry to say our model predicts you have diabetics. Go for actual diagnosis"
        return render_template('final.html',predicted_text2 = "We're sorry to say our model predicts you have diabetics. We recommend you go for actual diagnosis")

if __name__ == '__main__':
    app.run(debug=True)