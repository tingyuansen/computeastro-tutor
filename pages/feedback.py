import streamlit as st
from app_utils.menu import menu
import smtplib
from email.mime.text import MIMEText
import os

# Page info
st.set_page_config(page_title="Feedback", 
                   page_icon="./images/tutor_favicon.png", layout="wide")

st.markdown("<h1 style='text-align: center;'>Feedback</h1>", unsafe_allow_html=True)
# Display menu buttons
menu('Feedback')

# Content
st.markdown("""
<iframe src="https://docs.google.com/forms/d/e/1FAIpQLScX9lKI3ZK2gBq8nMcsk4TYAQ5oTL6JN24vYbxpGu3eOUu7Vg/viewform?embedded=true" width="100%" height="2411" frameborder="0" marginheight="0" marginwidth="0">Loading…</iframe>
""", unsafe_allow_html=True)