import streamlit as st
import pickle
import pdfplumber

# Load model, vectorizer, encoder
vectorizer = pickle.load(open('new_vectorizer.pkl','rb'))
model = pickle.load(open('new_model.pkl','rb'))
le = pickle.load(open('label_encoder.pkl','rb'))


# -------- Skill detection function --------
def detect_role_by_skills(text):
    text = text.lower()

    if "react" in text or "html" in text or "css" in text or "javascript" in text:
        return "Web Developer"
    elif "python" in text and "machine learning" not in text:
        return "Python Developer"
    elif "java" in text:
        return "Java Developer"
    elif "machine learning" in text or "data" in text or "nlp" in text:
        return "Data Scientist"
    else:
        return None


# -------- LOCAL GenAI Resume Analysis --------
def genai_resume_analysis(resume_text):

    text = resume_text.lower()

    profile_summary = "Candidate with strong technical background and project exposure."

    strengths = []
    missing_skills = []
    recommendations = []
    roadmap = []

    ats_score = 60

    # Strength detection
    if "python" in text:
        strengths.append("Strong Python programming skills")
        ats_score += 5

    if "machine learning" in text:
        strengths.append("Hands-on Machine Learning experience")
        ats_score += 10

    if "nlp" in text:
        strengths.append("Natural Language Processing knowledge")
        ats_score += 10

    if "project" in text:
        strengths.append("Real-world project experience")
        ats_score += 10

    if "git" in text:
        strengths.append("Version control and collaboration skills")
        ats_score += 5

    if "rest api" in text:
        strengths.append("Backend/API development exposure")
        ats_score += 5

    # Missing skills
    if "deployment" not in text:
        missing_skills.append("Deployment (Docker / AWS / Streamlit Cloud)")

    if "intern" not in text:
        missing_skills.append("Industry internship experience")

    if "system design" not in text:
        missing_skills.append("System design knowledge")

    # Recommendations
    recommendations.append("Build and deploy one end-to-end ML project")
    recommendations.append("Participate in hackathons")
    recommendations.append("Improve GitHub portfolio")
    recommendations.append("Learn cloud deployment")

    # Roadmap
    roadmap.append("Month 1: Strengthen DSA + Python")
    roadmap.append("Month 2: Build ML project + deploy")
    roadmap.append("Month 3: Apply for internships")
    roadmap.append("Month 4: Practice system design + interviews")

    if ats_score > 95:
        ats_score = 95

    return profile_summary, strengths, missing_skills, recommendations, roadmap, ats_score


# -------- Streamlit UI --------
st.title("GenAI Resume Analyzer")

st.write("Upload resume PDF OR paste text below")

# ---- PDF Upload ----
uploaded_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])

resume_text = ""

if uploaded_file:
    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                resume_text += text

    st.text_area("Extracted Resume Text", resume_text, height=200)

# ---- Manual Text Option ----
if not uploaded_file:
    resume_text = st.text_area("Paste Resume Text")


# -------- Prediction Button --------
if st.button("Analyze Resume"):

    if resume_text.strip() == "":
        st.warning("Please upload or paste resume first")

    else:

        # ---- ROLE PREDICTION ----
        skill_role = detect_role_by_skills(resume_text)

        if skill_role:
            st.success(f"Predicted Role: {skill_role}")
        else:
            vector = vectorizer.transform([resume_text])
            prediction = model.predict(vector)
            role = le.inverse_transform(prediction)[0]
            st.success(f"Predicted Role: {role}")


        # ---- LOCAL GENAI ANALYSIS ----
        st.subheader("GenAI Resume Analysis")

        profile, strengths, missing, rec, roadmap, ats = genai_resume_analysis(resume_text)

        st.write("### Profile Summary")
        st.write(profile)

        st.write("### ATS Score")
        st.progress(ats)

        st.write("### Key Strengths")
        for s in strengths:
            st.write("✔", s)

        st.write("### Missing Skills")
        for m in missing:
            st.write("⚠", m)

        st.write("### Career Recommendations")
        for r in rec:
            st.write("➡", r)

        st.write("### Learning Roadmap")
        for r in roadmap:
            st.write("📌", r)