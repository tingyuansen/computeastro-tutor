import streamlit as st

def menu(page_name):

    st.sidebar.page_link("main.py", label="Tutor", 
                            help="Return to Chatbot", use_container_width=True)
    st.sidebar.page_link("pages/student_usage.py", label="Usage Guidelines", 
                            help="Student Use Guidelines", use_container_width=True)
    st.sidebar.page_link('pages/about.py', label='About the Tutor', 
                            help='How the Tutor Works', use_container_width=True)
    st.sidebar.page_link('pages/copyright.py', label='Copyright', 
                            help='Copyright Information', use_container_width=True)
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Course Material")
    st.sidebar.page_link('pages/lectures.py', label='Lectures', 
                         help='Detailed Lecture Notes', use_container_width=True)
    st.sidebar.page_link('pages/tutorials_navigation.py', label='Tutorials', 
                         help='Hands-on Python Tutorials', use_container_width=True)
    st.sidebar.page_link('https://computeastro.streamlit.app/', label='Reference e-book', 
                         help='Chapters and Tutorials', use_container_width=True)
    st.sidebar.page_link('https://www.microsoft.com/en-us/research/uploads/prod/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf', 
                         label='Bishop\'s Textbook', 
                         help='Pattern Recognition and Machine Learning', use_container_width=True)
    st.sidebar.page_link('https://github.com/astroML/astroML/', 
                         label='AstroML', 
                         help='Statistics, Data Mining, and Machine Learning in Astronomy', use_container_width=True)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Support")
    st.sidebar.page_link('pages/bug_report.py', label='Report a Problem', 
                         help='Send us a message', use_container_width=True)
    st.sidebar.page_link('pages/feedback.py', label='Feedback Form', 
                         help='Complete a quick survey', use_container_width=True)