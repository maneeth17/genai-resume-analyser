
import streamlit as st
from predict import predict_resume

st.set_page_config(page_title="AI Resume Classifier", layout="centered")

st.title("AI Resume Classifier (Mac Ready)")
st.write("Paste your resume text and get predicted job category")

resume_text = st.text_area("Paste Resume Here", height=250)

if st.button("Predict Category"):
    if resume_text.strip():
        category = predict_resume(resume_text)
        st.success(f"Predicted Job Category: {category}")
    else:
        st.warning("Please paste resume text first")
