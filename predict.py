
import pickle

def load_model():
    model = pickle.load(open("model/finalmodel_xgboost.pkl", "rb"))
    vectorizer = pickle.load(open("model/vector.pkl", "rb"))
    return model, vectorizer

def predict_resume(resume_text):
    model, vectorizer = load_model()
    vector = vectorizer.transform([resume_text])
    prediction = model.predict(vector)
    return prediction[0]
