import streamlit as st
from app_utils.menu import menu
import smtplib
from email.mime.text import MIMEText
import os

# Page info
st.set_page_config(page_title="Support", 
                   page_icon="./images/tutor_favicon.png", layout="wide")

st.markdown("<h1 style='text-align: center;'>Support</h1>", unsafe_allow_html=True)
# Display menu buttons
menu('support')

def send_email(subject, body, sender, sender_password, recipient):
    msg = MIMEText(body)
    msg['Subject'] = subject
    msg['From'] = sender
    msg['To'] = recipient
    with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp_server:
       smtp_server.login(sender, sender_password)
       smtp_server.sendmail(sender, recipient, msg.as_string())
    print("Message sent!")

def send_email_support(user_email, message):
    sender = 'build.ai.tutors@gmail.com'
    recipient = 'build.ai.tutors@gmail.com'
    sender_password = os.environ['EMAIL_PASSWORD']

    subject = 'CompAstro: Bug Report'
    #message = message.replace('\n', '<br>')
    body = 'User: ' + user_email + '\n\n' + message
    send_email(subject, body, sender, sender_password, recipient)


with st.columns((1, 6, 1))[1]:

    with st.container(border=True):

        request = st.empty()
        text = st.empty()
        email = st.empty()
        button = st.empty()

        request.markdown("""
Please send us a message if you:
- Have a question
- Want to request a feature
- Found a bug to report
        """)
        user_email = email.text_input("Email (optional):", value="", placeholder='Your email address')
        message = text.text_area("Message:", value="", height=100, 
                                 key="1", placeholder='👋 All questions and suggestions welcome here!',  label_visibility='collapsed')

        if button.button("Send Message 📤", type="primary", use_container_width=True):
            with st.spinner("Sending message..."):
                send_email_support(user_email, message)
            if user_email:
                st.success("Message sent! We'll be back in touch soon 📨")
            else:
                st.success("Message sent! Thank you for your feedback 🙏")
            request.empty()
            email.empty()
            text.empty()
            button.empty()