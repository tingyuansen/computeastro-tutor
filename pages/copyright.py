import streamlit as st
from app_utils.menu import menu

st.set_page_config(page_title="Tutor", 
                   page_icon="./images/tutor_favicon.png", layout="wide")

# Display Menu
menu('Copyright')

# Title
st.markdown("<h1 style='text-align: center; '>Copyright Information</h1>", unsafe_allow_html=True)

# Content
st.markdown("""
This AI tutoring system was specifically developed for ASTRON 5550: Advanced Astronomical Data Analysis, offered at The Ohio State University during Spring 2024. 
The multi-agent collaborative framework and educational content have been carefully tailored to support the learning objectives of this course. 
While we believe this AI tutoring system has broader applications in education, we request that any adaptation or implementation of this system include appropriate attribution to its original context and developers: 
  - Teaghan O'Briain ([obriaintb@gmail.com](mailto:obriaintb@gmail.com)) and
  - Yuan-Sen Ting ([ting.74@osu.edu](mailto:ting.74@osu.edu)) at The Ohio State University.
""")