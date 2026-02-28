import streamlit as st
from app_utils.menu import menu

st.set_page_config(page_title="Tutor", 
                   page_icon="./images/tutor_favicon.png", layout="wide")

# Display Menu
menu('Usage')

# Title
st.markdown("<h1 style='text-align: center; '>Student Use Guidelines</h1>", unsafe_allow_html=True)

# Content
st.markdown("""

Students are encouraged to utilize this AI tutor as a learning tool, including for coursework assistance. 
Developing skills in responsible AI usage and critical evaluation of AI-generated responses is an essential component of modern education. 
To maximize learning outcomes, we recommend that students first **attempt assignments independently before consulting AI tools**.

## Why Use *This* Tutor? 🤔

While you're welcome to use any AI tool, this course-specific tutor offers unique advantages:

- Specialized knowledge of course content and assignments
- Reduced hallucination through careful knowledge base curation
- Educational approach that promotes deep understanding
- Integration with course materials and learning objectives

> **Remember:** The goal isn't just to get answers - it's to develop both your computational astronomy expertise AND your ability to effectively collaborate with AI tools. 🌟

## Documentation is Key 📝

When using AI tools (including this tutor) for assignments, you'll need to document your experience:

- Which AI tools you used and why
- Your successful and unsuccessful interactions
- How you improved your prompting strategy
- Your critical analysis of AI-generated responses
- What you learned about effectively using AI tools

Each assignment will include a dedicated section for this reflection. Think of it as building your AI collaboration skills - an increasingly valuable capability in astronomy and beyond!

> **💡 Tip:** You can save your chat by clicking the "⬇️ Download Chat" button.

## How to Make the Most of Your AI Tutor 🚀

1. **Start with Your Own Thinking** 
   - First tackle assignments independently - this builds crucial problem-solving skills
   - When stuck, try to identify specifically what's confusing you
   - Use the tutor to validate or challenge your understanding

2. **Ask Great Questions** 
   - Be specific about what you don't understand
   - Share your current thinking - even if you're not sure it's correct
   - Break complex problems into smaller parts
   - Follow up if you need more clarification

3. **Leverage Different Types of Help**

   🎓 **Understanding Concepts**
   - Ask for explanations of theoretical foundations
   - Example: "Can you help me understand the math involved in k-means clustering?"
   - Example: "Why does ReLU activation work better than sigmoid in this case?"

   💻 **Coding Support**
   - Get help with implementation challenges
   - Debug problematic code
   - Learn best practices and optimization techniques
   - Example: "How can I add early stopping to my autoencoder?"
   - Example: "My GMM implementation is running slowly - how can I make it more efficient?"

   📚 **Research Guidance**
   - Find relevant papers for your projects
   - Understand how techniques are applied in astronomy
   - Example: "Can you recommend papers about machine learning in radial velocity measurements?"
   - Example: "What papers should I read to understand PCA applications in astronomy?"

4. **Engage in Dialogue**
   - Ask "why" and "how" questions to deepen your understanding
   - Challenge the tutor's explanations if they don't make sense
   - Request different examples if the first ones don't click
   - Build on previous conversations to develop deeper understanding

> **💡 Pro Tips:**
> - When asking about code, share what you've tried and any error messages
> - For complex topics, break them down into smaller questions
> - If working on a project, ask about both implementation AND relevant research papers
> - Save interesting conversations using the "⬇️ Download Chat" button for future reference

> **Remember:** The tutor is designed to be your learning partner - it can explain concepts, help with code, AND point you to relevant research. Use all these capabilities to enhance your learning! 🌟
""")