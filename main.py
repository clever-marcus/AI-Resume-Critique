import streamlit as st
import PyPDF2
import io
import os
import google.generativeai as genai
from dotenv import load_dotenv

# --- Load Environment Variables ---
load_dotenv()

st.set_page_config(page_title="AI Resume Critique", page_icon="📄", layout="centered")
st.title("AI Resume Critiquer 💼")
st.markdown("Upload your resume and get **AI-powered feedback** tailored to your career goals.")

# --- Check API Key ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    st.error("🚨 Missing GEMINI_API_KEY. Please add it to your .env file.")
    st.stop()

# --- Configure Gemini ---
genai.configure(api_key=GEMINI_API_KEY)

# --- Set model with advanced config ---
generation_config = {
    "temperature": 0.7,  # how creative the output is
    "top_p": 0.9,        # nucleus sampling
    "top_k": 40,         # how many tokens to sample from
    "max_output_tokens": 3000,  # controls response length
}

safety_settings = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
]

model = genai.GenerativeModel(
    model_name="models/gemini-2.5-flash",
    generation_config=generation_config,
    safety_settings=safety_settings,
)

# --- Streamlit UI ---
uploaded_file = st.file_uploader("📎 Upload your resume (PDF or TXT)", type=["pdf", "txt"])
job_role = st.text_input("🎯 Enter the job role you're applying for (optional)")

analyze = st.button("🔍 Analyze Resume")

# --- PDF/Text Extractor ---
def extract_text_from_pdf(pdf_file):
    pdf_reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text() + "\n"
    return text

def extract_text_from_file(uploaded_file):
    if uploaded_file.type == "application/pdf":
        return extract_text_from_pdf(io.BytesIO(uploaded_file.read()))
    return uploaded_file.read().decode("utf-8")

# --- Main Logic ---
if analyze and uploaded_file:
    try: 
        file_content = extract_text_from_file(uploaded_file)

        if not file_content.strip():
            st.error("File does not have any content...")
            st.stop()

        conversational_prompt = f"""
        You are an experienced HR recruiter and career coach. 
        Review this resume as if you’re having a friendly conversation with the applicant. 
        Use a professional but encouraging tone. 

        ✅ Give praise where the resume is strong.  
        ⚠️ Point out areas that could improve — be specific but kind.  
        💡 Give real-world suggestions (like “try quantifying results” or “add a summary section”).  

        The person is applying for: {job_role if job_role else 'general job roles'}

        Here’s their resume content:
        {file_content}

        Please structure your feedback with short, conversational sections:
        - First Impression
        - Strengths
        - Areas to Improve
        - Final Advice
        """

        model = genai.GenerativeModel("models/gemini-2.5-flash")
        response = model.generate_content(conversational_prompt)

        st.markdown("### 🗣️ AI Recruiter Feedback")
        st.write(response.text)

    except Exception as e: 
        st.error(f"❌ An error occurred: {str(e)}")

