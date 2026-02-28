import streamlit as st
import os
import re
from app_utils.menu import menu
st.set_page_config(page_title="Tutorial", 
                   page_icon="./images/tutor_favicon.png", layout="wide")

# Display Menu
menu('Tutorials')

# Get filename from query params
params = st.query_params
if 'file' in params:
    filename = params['file']
else:
    filename = 'Tutorial_2'

# Get path to tutorials directory
script_dir = os.path.dirname(os.path.abspath(__file__))
tutorials_dir = os.path.join(script_dir, '..', 'tutorials')

# Load markdown file
with open(os.path.join(tutorials_dir, f'{filename}.md'), 'r') as file:
    markdown_text = file.read()


# Split the markdown text by image references
# This regex matches both ![alt](path) and output_X_0.png patterns
parts = re.split(r'(!\[.*?\]\(.*?\)|output_\d+_\d+\.png)', markdown_text)

# Process each part
for part in parts:
    if part:  # Skip empty parts
        # Check if this part is an image reference
        if re.match(r'!\[.*?\]\(.*?\)', part):
            # Extract image path from markdown image syntax
            image_path = re.findall(r'!\[.*?\]\((.*?)\)', part)[0]
            # Clean up image path and display image
            image_path = re.sub(r'^[./]+', '', image_path)
            full_path = os.path.join(tutorials_dir, image_path)
            if os.path.exists(full_path):
                st.image(full_path)
        elif re.match(r'output_\d+_\d+\.png', part):
            # Handle output_X_0.png pattern
            full_path = os.path.join(tutorials_dir, part)
            if os.path.exists(full_path):
                st.image(full_path)
        else:
            # Display markdown text
            st.markdown(part)