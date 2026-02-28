import streamlit as st
from app_utils.menu import menu

st.set_page_config(page_title="Tutor", 
                   page_icon="./images/tutor_favicon.png", layout="wide")

# Display Menu
menu('About')

# Title
st.markdown("<h1 style='text-align: center; '>How the Tutor Works</h1>", unsafe_allow_html=True)

# Content
st.markdown("""
The Computational Astronomy Tutor is built on a sophisticated multi-agent architecture that combines several specialized AI components working in harmony. 

### Core Components

#### The ReAct Agent

At the heart of the system is the ReAct (Reasoning and Action) Agent, which serves as the primary coordinator for all interactions. Think of it as an experienced teaching assistant who:

- First analyzes each student question to understand its true intent
- Breaks down complex queries into manageable steps
- Decides which knowledge sources would be most helpful
- Orchestrates the gathering of relevant information
- Aggregates the information and synthesizes a response
- Ensures all responses meet educational standards

What makes this agent special is its ability to "think through" problems step-by-step, much like an experienced educator would. 
For each student interaction, it follows a structured thought process to determine the best way to help while maintaining educational value.

#### The Knowledge Base Agents (RAG System)

The system maintains five specialized knowledge bases, each powered by a Retrieval-Augmented Generation (RAG) agent:

**Lecture Material Agent**
- Primary source of information for this course
- Contains detailed theoretical explanations from course lectures
- Ensures responses align with course-specific content and learning objectives

**e-book Chapter Material Agent**
- Specializes in theoretical foundations and conceptual understanding
- Maintains comprehensive knowledge of chapter material from Ting's e-book
- Ensures explanations align with course learning objectives

**Tutorial Content Agent**
- Focuses on practical implementations and coding examples
- Provides guidance on debugging and best practices
- Maintains knowledge of all course tutorials and exercises
- Helps translate theoretical concepts into working code

**Research Papers Agent**
- Recommends relevant academic papers and research to help students with assignments and projects
- Connects course concepts to real-world applications
- Provides examples of techniques used in actual research

**Textbook Agents**
- Provides access to advanced theoretical concepts from authoritative textbooks/Github repositories:
  - Bishop's "Pattern Recognition and Machine Learning": Advanced statistical and machine learning foundations
  - The AstroML Repo, which is based on Ivezic's "Statistics, Data Mining, and Machine Learning in Astronomy"
- Helps bridge gaps between course material and advanced topics
- Connects theoretical concepts to practical astronomical applications            

These agents use advanced vector embeddings to find the most relevant content for each query. 
Rather than simple keyword matching, they understand the semantic meaning of questions and can find related content even when the exact terms don't match.

#### The Moderation System

Every response is evaluated by a Moderator Agent that ensures:

- Technical accuracy and appropriateness
- The difficulty level matches the course context
- Consistent educational tone
- Prevention of giving away direct answer provision without proper learning context
- Mathematical notation and code examples follow course standards

If a response is deemed "inappropriate", the moderator will provide feedback to the main ReAct agent, which will then adjust the response until it is deemed appropriate.

### The Learning Process

When a student asks a question, here's what happens behind the scenes:

1. **Initial Analysis**
   - The ReAct Agent receives the question and analyzes its intent
   - It determines which aspects require theoretical understanding, practical guidance, or research context
   - A response strategy is planned, often involving multiple steps

2. **Information Gathering**
   - The relevant RAG agents are consulted based on the question's needs
   - Each agent searches its knowledge base for relevant content
   - Information is gathered from multiple sources when needed

3. **Response Synthesis**
   - The ReAct Agent combines information from various sources
   - Complex concepts are broken down into manageable steps
   - Relevant examples and resources are included

4. **Quality Control**
   - The moderation system reviews the response
   - Checks for educational appropriateness and accuracy
   - Ensures the response encourages critical thinking
   - Verifies that all mathematical notation and code examples are correct

5. **Chat History**
   - The system maintains context from previous interactions in the conversation
   - This allows the tutor to build a history of the student's learning progress and provide more personalized and relevant responses.

### Educational Philosophy

The system is built on several key educational principles:

1. **Guided Discovery**
   - Students are led to discover solutions rather than being given answers
   - Questions are often answered with strategic follow-up questions
   - Hints and suggestions guide students toward understanding

2. **Comprehensive Understanding**
   - Theoretical concepts are connected to practical applications
   - Mathematical foundations are emphasized when relevant
   - Real-world examples demonstrate practical significance

3. **Skill Development**
   - Problem-solving strategies are emphasized
   - Critical thinking is encouraged through targeted questions
   - Debugging and troubleshooting skills are developed
   - Best practices in coding and analysis are reinforced

4. **Academic Integrity**
   - Responses maintain appropriate academic rigor
   - Direct solutions are not provided for assignments
   - Students are encouraged to develop independent problem-solving skills
   - Usage of AI tools is transparent and documented
""")