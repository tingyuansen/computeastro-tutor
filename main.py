from app_utils.setup import setup_environment
import streamlit as st
import time
try:
    __import__('pysqlite3')
    import sys
    sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
except:
    pass

from agents.react_agent import AstroReActAgent
from app_utils.save_to_html import download_chat_button, escape_markdown
from app_utils.logging import setup_papertrail_logging
from app_utils.menu import menu
from app_utils.unzip_paper_chroma import ensure_sqlite_file
# Set up logging
#if 'PAPERTRAIL_PORT' in os.environ:
logger = setup_papertrail_logging()
#else:
#    print('No Papertrail logging')
#    logger = None

st.set_page_config(page_title="Tutor", 
                   page_icon="./images/tutor_favicon.png", layout="wide")
avatar = {"user": "./images/student_avatar_4.png",
          "assistant": "./images/tutor_favicon.png"}

# Display Menu
menu('Tutor')

if "check_sqlite" not in st.session_state:
    st.session_state.check_sqlite = False

if not st.session_state.check_sqlite:
    ensure_sqlite_file()
    st.session_state.check_sqlite = True

# Title
st.markdown("<h1 style='text-align: center; '>Computational Astronomy Tutor</h1>", unsafe_allow_html=True)
st.markdown("<h4 style='text-align: center; color: #808080;'>ASTRON 5550 Advanced Astronomical Data Analysis</h4>", unsafe_allow_html=True)

# Display Tutor Profile Image
tutor_image_url = "./images/tutor_favicon.png"
col1, col2, col3 = st.columns((1,0.4,1.1))
col2.image(tutor_image_url)

# Interaction Tips
with st.expander("**Tips for Getting Started 🚀**"):
    st.markdown('''
- To get the best results, be as specific as you can.
- Ask follow-up questions if you are still unclear.
- To help type math, use the following keyboard shortcuts:
    - × : `*`
    - ÷ : `/`
    - Powers: `x^2`
    - Square root: `\sqrt{x}`
- Example Prompts to Get Started:
    - "Summarize Lecture 4 on Linear Regression"
    - "Explain the math involved in the k-means clustering algorithm."
    - "Can you recommend some papers to help me get started on my project on PCA?"
    - "Which lecture covers Linear Regression with Input Uncertainties?"
    - "What are some papers that discuss machine learning approaches for calibrating radial velocity measurements?"
    - "How do I code prediction uncertainties in linear regression?"
    ''')

reset_chat = st.session_state.get('reset_chat', False)
if "messages" not in st.session_state or reset_chat:

    # Initialize Chat History
    st.session_state["messages"] = [{"role": "assistant", "content": """I'm here to help you succeed in your computational astronomy course! I can assist with:

- Course concepts and theoretical explanations
- Data analysis and coding support
- Paper recommendations for assignments and projects

How can I help you today?"""}]
    st.session_state['reset_chat'] = False

    # Load Tutor
    st.session_state['tutor'] = AstroReActAgent(reset_chapter_index=False,
                                                reset_tutorial_index=False,
                                                verbose=True, logger=logger)


# Function to stream text word by word
def stream_text(text):
    sentence = ""
    for letter in text:
        sentence += letter
        yield sentence

if "stream_init_msg" not in st.session_state:
    st.session_state.stream_init_msg = True

# Display conversation
if len(st.session_state.messages)>0:
    if st.session_state.stream_init_msg:
        msg = st.session_state.messages[0]
        with st.chat_message(msg["role"], avatar=avatar[msg["role"]]):
            intro_msg = rf"{msg["content"]}"
            with st.empty():
                for char in stream_text(intro_msg):
                    st.markdown(char)
                    time.sleep(0.01)
        st.session_state.stream_init_msg = False
    else:
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                st.chat_message(msg["role"], avatar=avatar[msg["role"]]).markdown(escape_markdown(rf"{msg["content"]}"))
            else:
                st.chat_message(msg["role"], avatar=avatar[msg["role"]]).markdown(rf"{msg["content"]}")

# Button for downloading the messages to a html file.
col1, col2, col3 = st.columns((1.5, 0.5, 0.5))
download_chat_session = download_chat_button('⬇️ Download Chat', 'Compuational Astronomy AI Tutor', col2)

# Button for resetting the chat.
with col3:
    if st.button("🔄 Reset Chat", use_container_width=True, help="Reset chat"):
        st.session_state['reset_chat'] = True
        st.rerun()

# Chat input
if prompt := st.chat_input():

    # Append user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user", avatar=avatar["user"]).markdown(escape_markdown(prompt))

    # Use a spinner to indicate LLM processing
    with st.spinner('Thinking...'):
        # Get response from LLM
        max_retries = 3
        retry_count = 0
        while retry_count < max_retries:
            try:
                response = st.session_state['tutor'].get_response(prompt, reset=False)
                break  # Success - exit the loop
            except Exception as e:
                if 'ResourceExhausted: 429' in str(e) and retry_count < max_retries - 1:
                    retry_count += 1
                    time.sleep(3)  # Wait 3 seconds before retrying
                    continue
                # If it's not a ResourceExhausted error or we've run out of retries
                response = f"Error: {e}"
                if retry_count == max_retries - 1 and 'ResourceExhausted: 429' in str(e):
                    response = f"Error: Maximum retries reached. {e}"
                break
    
    # Append response to chat history
    st.session_state.messages.append({"role": "assistant", "content": rf"{response}"}) 

    # Display response
    with st.chat_message("assistant", avatar=avatar["assistant"]):
        with st.empty():
            for char in stream_text(response):
                st.markdown(rf"{char}")
                time.sleep(0.01)
    #st.write(response)
    st.rerun()