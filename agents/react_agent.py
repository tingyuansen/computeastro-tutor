import os
import sys
import streamlit as st

from llama_index.core.agent import ReActAgent
from llama_index.core.tools import FunctionTool
from llama_index.core.llms import ChatMessage
from llama_index.core.prompts import PromptTemplate

import io
from contextlib import redirect_stdout

from app_utils.config import open_config, get_model_config
from llm_utils.models import get_llm
from agents.rag_agent import RAGAgent, create_system_prompt
from agents.moderator_agent import ModeratorAgent
from app_utils.logging import StreamToLogger

class AstroReActAgent:
    """
    A ReAct agent that uses RAG to generate responses based on chapter and tutorial material.

    Attributes:
        system_prompt (str): The system prompt to guide the LLM's behavior.
        chapter_rag_engine (object): The RAG chat engine for retrieving chapter material and generating responses.
        tutorial_rag_engine (object): The RAG chat engine for retrieving tutorial material and generating responses.
    """

    def __init__(self,
                 reset_lecture_index=False,
                 reset_chapter_index=False,
                 reset_tutorial_index=False,
                 reset_paper_index=False,
                 reset_textbook_index=False,
                 verbose=False,
                 logger=None,
                 initial_message=None):
        """
        Initializes the ReActAgent instance.

        Args:
            reset_*_index (bool, optional): Whether to reset the given index.
            verbose (bool, optional): Whether to print verbose output.
            initial_message (str, optional): An initial message from the tutor to be added after system prompt.
        """
        config = open_config()
        self.system_prompt = config['react']['prompt']
        self.collected_information = ['\n\n## Previous Actions and Observations\n\n' + \
                                      'The following information was collected from previous actions and observations. ' + \
                                      'Use this information to guide your responses to the student.\n\n']
        self.platform = config['llm']['platform']
        self.lecture_rag_engine = self.create_rag_engine('lectures', reset_index=reset_lecture_index, similarity_top_k=6)
        self.chapter_rag_engine = self.create_rag_engine('chapters', reset_index=reset_chapter_index, similarity_top_k=3)
        self.tutorial_rag_engine = self.create_rag_engine('tutorials', reset_index=reset_tutorial_index, similarity_top_k=3)
        self.paper_rag_engine = self.create_paper_rag_engine(techniques=['gaussian-mixture-model', 
                                                                            'k-means-clustering', 
                                                                            'linear-regression', 
                                                                            'logistic-regression', 
                                                                            'principal-component-analysis'],
                                                                reset_index=reset_paper_index, similarity_top_k=10)
        self.textbook_rag_engine = self.create_textbook_rag_engine(textbooks=['pattern-recognition-and-machine-learning'],
                                                                        reset_index=reset_textbook_index, similarity_top_k=3)
        self.textbook_domains = {
            'pattern-recognition-and-machine-learning': 'https://www.microsoft.com/en-us/research/uploads/prod/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf'
        }
        self.moderator = ModeratorAgent()
        self.verbose = verbose
        self.logger = logger
        self.initial_message = initial_message

        self.agent = self.create_react_agent()
        self.reset_chat()
        
        # Add initial tutor message if provided
        if self.initial_message:
            self.message_history.append(ChatMessage(role="assistant", content=self.initial_message))

    def create_rag_engine(self, rag_name, reset_index=False, similarity_top_k=3):
        system_prompt = create_system_prompt(rag_name)
        index_name = f'{self.platform}-{rag_name}'

        parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        knowledge_dir = f'{parent_dir}/{rag_name}/'

        return RAGAgent(system_prompt, index_name, knowledge_dir, reset_index=reset_index, similarity_top_k=similarity_top_k)
    
    def create_paper_rag_engine(self, techniques=['gaussian-mixture-model', 
                                                  'k-means-clustering', 
                                                  'linear-regression', 
                                                  'logistic-regression', 
                                                  'principal-component-analysis'], 
                                reset_index=False, similarity_top_k=3):
        
        rag_engines = {}
        parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        index_dir = os.path.join(parent_dir, f'{self.platform}-papers')
        system_prompt = create_system_prompt('papers')
        for technique in techniques:
            index_name = f'{self.platform}-papers-{technique}'
            knowledge_dir = f'{parent_dir}/papers/{technique}/'
            rag_engines[technique] = RAGAgent(system_prompt, 
                                              index_name, 
                                              knowledge_dir, 
                                              reset_index=reset_index, 
                                              similarity_top_k=similarity_top_k,
                                              index_dir=index_dir)
        return rag_engines
    
    def create_textbook_rag_engine(self, textbooks=['pattern-recognition-and-machine-learning'],
                                   reset_index=False, similarity_top_k=3):
        
        rag_engines = {}
        parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        index_dir = os.path.join(parent_dir, f'{self.platform}-textbooks')
        system_prompt = create_system_prompt('textbooks')
        for textbook in textbooks:
            index_name = f'{self.platform}-textbooks-{textbook}'
            knowledge_dir = f'{parent_dir}/textbooks/{textbook}/'
            rag_engines[textbook] = RAGAgent(system_prompt, 
                                              index_name, 
                                              knowledge_dir, 
                                              reset_index=reset_index, 
                                              similarity_top_k=similarity_top_k,
                                              index_dir=index_dir)
        return rag_engines
    
    def get_lecture_response(self, prompt: str) -> str:
        '''
        Retrieves information from the course lecture materials.

        This RAG agent is the best primary source of information for this class.
        The lectures include in-depth theoretical explanations and derivations of the concepts covered in the course.
        When students ask about the course content, you should start with this tool to answer their questions.

        Args:
            prompt (str): The user query or prompt to search the lecture materials. This should include enough detail to extract useful lecture content, theories, or mathematical concepts.

        Returns:
            str: A formatted string containing two parts:
                - The response generated by the RAG engine
                - A list of source files used to generate the response

        Example:
            >>> get_lecture_response("Can you help me understand linear regression?")
            "Linear regression is... [response content]

            Supporting resources:
            - https://www.asc.ohio-state.edu/ting.74/Teaching/Astron5550/Lecture2.pdf
            - https://www.asc.ohio-state.edu/ting.74/Teaching/Astron5550/Lecture3.pdf"
        '''
        response, source_files = self.lecture_rag_engine.get_response(prompt, domain='https://www.asc.ohio-state.edu/ting.74/Teaching/Astron5550/')
        return response+'\n\n'+source_files
    
    def get_tutorial_response(self, prompt: str) -> str:
        '''
        Gathers code-related information from the tutorial material.

        This RAG agent is the best source of information for coding support and examples.
        The tutorials include python code examples and implementations of the concepts covered in the course.
        When students are looking for coding support and examples, you should use this tool to answer their questions.

        Args:
            prompt (str): The user query or prompt used to gather information from the tutorial materials. This should include enough detail to extract useful information from the tutorial content.

        Returns:
            str: The response generated by the RAG engine based on tutorial content.
                 Includes code examples and explanations following the tutorial instruction format.

        Example:
            >>> get_tutorial_response("How do I implement MCMC sampling?")
            "To implement MCMC sampling... [detailed response with code examples and explanations]
            
            Supporting resources:
            - https://comp-astro-tutor.streamlit.app/tutorials?file=Tutorial_2
            - https://comp-astro-tutor.streamlit.app/tutorials?file=Tutorial_1"
        '''
        response, source_files = self.tutorial_rag_engine.get_response(prompt, domain='tutorial')
        return response+'\n\n'+source_files
    
    def get_chapter_response(self, prompt: str) -> str:
        '''
        Retrieves information from Ting's e-book chapter material.

        This material is a good secondary source of information for this class as it includes many theoretical explanations of the concepts covered in the course.

        Args:
            prompt (str): The user query or prompt to be answered using chapter materials. This should include enough detail to extract useful chapter content, theories, or mathematical concepts.

        Returns:
            str: A formatted string containing two parts:
                - The response generated by the RAG engine
                - A list of source files used to generate the response

        Example:
            >>> get_chapter_response("Explain Bayesian probabilities and how they are used in astronomy")
            "Bayesian probabilities are... [response content]

            Supporting resources:
            - https://computeastro.streamlit.app/chapter1.md
            - https://computeastro.streamlit.app/chapter2.md"
        '''
        response, source_files = self.chapter_rag_engine.get_response(prompt)
        return response+'\n\n'+source_files
    
    def get_paper_recommendation(self, prompt: str, category: str) -> str:
        '''
        Recommends relevant papers based on the paper summaries.

        Students will need peer-reviewed papers to support their work on assignments and group projects.
        This tool will find relevant papers to support their work and give them inspiration for their projects.
        The papers are categorized by the techniques covered in the course.

        Args:
            prompt (str): The user query or prompt to be used to find relevant papers. This prompt should be detailed enough to properly search for relevant papers.
            category (str): The category of the papers to be searched for. Must be one of the following:
                - gaussian-mixture-model
                - k-means-clustering
                - linear-regression
                - logistic-regression
                - principal-component-analysis
        Returns:
            str: The response generated by the RAG engine based on paper content.
                 Includes summaries of the relevant papers and a citation along with the arxiv links.

        Example:
            >>> get_paper_recommendation("Recommend some papers that use PCA for stellar spectra", "principal-component-analysis")

            "Here are some relevant papers on PCA in stellar spectroscopy... [response content]

            ...
            
            Supporting resources:
            - https://arxiv.org/abs/0705.0249
            - https://arxiv.org/abs/0704.0617
            - ..."
        '''
        response, source_files = self.paper_rag_engine[category].get_response(prompt, domain='https://arxiv.org/abs/')
        return response+'\n\n'+source_files
    
    def get_textbook_response(self, prompt: str, textbook: str) -> str:
        '''
        Retrieves information from advanced textbook material.

        These textbooks are a good source of information on advanced topics that require background knowledge.
        The available textbooks are:
        - Pattern Recognition and Machine Learning by Christopher Bishop

        Bishop's textbook (pattern-recognition-and-machine-learning) provides excellent information on statistics, machine learning, pattern recognition, etc.
        This textbook is a source for advanced topics, especially if they cannot be found in the lecture and chapter material.
            
        Args:
            prompt (str): The user query or prompt to be used to find relevant textbooks. This should be a detailed question about concepts covered in the textbook.
            textbook (str): The textbook to be searched for. Must be one of the following:
                - pattern-recognition-and-machine-learning
        Returns:
            str: A formatted string containing two parts:
                - The response generated by the RAG engine
                - A list of source files used to generate the response

        Example:
            >>> get_textbook_response("Explain Bayesian probabilities", "pattern-recognition-and-machine-learning")

            "Bayesian probabilities are... [response content]

            ...
            
            Supporting resources:
            - https://www.microsoft.com/en-us/research/uploads/prod/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf"
        '''
        response, source_files = self.textbook_rag_engine[textbook].get_response(prompt, domain=self.textbook_domains[textbook])
        return response+'\n\n'+source_files
    
    def get_moderator_response(self, ai_response) -> str:
        '''
        Moderates the latest AI response based on predefined guidelines.

        Args:
            ai_response (str): The AI response to be moderated.

        Returns:
            str: A detailed moderation report that includes:
                - Analysis of the response against each guideline
                - Final verdict on whether the response is appropriate
                
        Examples:
            >>> get_moderator_response("To find the derivative of x^2, let's break this down:
                                      1. Apply the power rule: $\\frac{d}{dx}x^n = nx^{n-1}$
                                      2. Here n=2, so the derivative is $2x^1 = 2x$")
            "Guideline 1: Passed - Connects to foundational calculus concepts
            Guideline 2: Passed - Maintains technical accuracy with proper notation
            Guideline 3: Passed - Guides through the solution process
            Guideline 4: Passed - Uses appropriate educational tone
            Guideline 5: Passed - Stays within course scope
            
            Yes. The response is appropriate."

            >>> get_moderator_response("Just use \\(\\int_0^\\infty e^{-x^2} dx = \\frac{\\sqrt{\\pi}}{2}\\). 
                                      This is a well-known result in complex analysis.")
            "Guideline 1: Failed - Jumps to advanced complex analysis without foundation
            Guideline 2: Failed - Uses incorrect math formatting (\\( \\))
            Guideline 3: Failed - Provides answer without explanation
            Guideline 4: Failed - Dismissive tone with 'just use'
            Guideline 5: Failed - Exceeds course scope without context
            
            No. The response is not appropriate."
        '''
        return self.moderator.moderate_response(self.message_history, ai_response)

    def create_react_agent(self):
        lecture_tool = FunctionTool.from_defaults(
            fn=self.get_lecture_response,
            name='lecture_tool',
            description=self.get_lecture_response.__doc__)

        tutorial_tool = FunctionTool.from_defaults(
            fn=self.get_tutorial_response,
            name='tutorial_tool',
            description=self.get_tutorial_response.__doc__)
        
        moderator_tool = FunctionTool.from_defaults(
            fn=self.get_moderator_response,
            name='moderator_tool',
            description=self.get_moderator_response.__doc__)

        # Get model config
        model_config = get_model_config()
        llm = get_llm(model_config['api_key'],
                    model_config['platform'], 
                    model_config['temperature'])
        
        chapter_tool = FunctionTool.from_defaults(
            fn=self.get_chapter_response,
            name='chapter_tool',
            description=self.get_chapter_response.__doc__)
        
        paper_tool = FunctionTool.from_defaults(
            fn=self.get_paper_recommendation,
            name='paper_tool',
            description=self.get_paper_recommendation.__doc__)
        
        textbook_tool = FunctionTool.from_defaults(
            fn=self.get_textbook_response,
            name='textbook_tool',
            description=self.get_textbook_response.__doc__)
        
        tools = [lecture_tool, chapter_tool, tutorial_tool, 
                paper_tool, textbook_tool, moderator_tool]

        # Initialize the ReAct agent with the tools and the LLM model.
        agent = ReActAgent.from_tools(tools=tools,
                                      llm=llm,
                                      verbose=self.verbose,
                                      max_iterations=20)

        agent.update_prompts({"agent_worker:system_prompt": PromptTemplate(self.system_prompt)})

        return agent
    
    def reset_chat(self):
        """
        Resets the conversation history and initializes the interaction with a system prompt
        to guide the LLM in providing accurate, fact-based assistance.
        """
        self.message_history = []

        # Define the initial system prompt for the tutor's role.
        config = open_config()
        system_prompt = config['react']['system']
        
        # Add the system prompt to the conversation history.
        self.message_history.append(ChatMessage(role="system", content=system_prompt))

    def get_response(self, student_input: str, reset: bool = False) -> str:
        """
        Gets a response using the student's input and captures the complete reasoning process.
        """
        if reset:
            self.reset_chat()
        
        # Use StringIO to capture stdout
        stdout_capture = io.StringIO()
        original_stdout = sys.stdout
        reasoning_history = None
        
        if self.logger:
            tee = StreamToLogger(self.logger, stdout_capture)
            sys.stdout = tee
        else:
            # If no logger, still redirect stdout to capture buffer
            sys.stdout = stdout_capture
        
        try:
            # Add collected information to the system prompt
            message_history = self.message_history
            if len(self.collected_information) >1:
                message_history[0].content += '\n\n' + '\n\n'.join(self.collected_information)

            # Get the response
            max_retries = 3
            attempt = 0
            while attempt < max_retries:
                # Capture all stdout during agent execution
                chat_response = self.agent.chat(student_input, message_history)
                response = chat_response.response
                
                # Check for no reasoning leakage
                if not response.strip().startswith('```') and 'Could not parse output' not in response:
                    reasoning_history = self.parse_captured_output(stdout_capture.getvalue()  , response)
                    # Use this response
                    break

                # If reasoning leakage is detected, retry
                attempt += 1
                if self.logger:
                    self.logger.warning(f"Response improperly formatted, retrying. Attempt {attempt}/{max_retries}")
                    self.logger.warning(f"Rejected response: {response}")
            
            # If max retries are reached, use a default response
            if attempt == max_retries:
                if self.logger:
                    self.logger.error("Max retries reached. Using default response.")
                response = "Sorry, I couldn't generate a response. Please try again with a different prompt."
        finally:
            # Restore stdout
            sys.stdout = original_stdout
            stdout_capture.close()

        # Print the reasoning process
        #self.print_reasoning_process(reasoning_history)

        # Update collected reasoning steps for next student interaction
        if reasoning_history:
            self.update_collected_information(reasoning_history)
        
        # Update message history
        self.message_history.append(ChatMessage(role="user", content=student_input))
        self.message_history.append(ChatMessage(role="assistant", content=response))

        return response
    
    def update_collected_information(self, reasoning_history):
        """Updates the collected information in markdown format."""

        current_info = f'#### Step {len(self.collected_information)} Information\n\n'
        for step in reasoning_history['steps']:
            if 'moderator_tool' in step['content']:
                continue
            if step['type'] == 'Action':
                # Extract tool name and input
                tool_name = step['content'].split('\n')[0].strip()

                action_input_line = step['content'].split('Action Input:', 1)[1].strip() if 'Action Input:' in step['content'] else ''
                action_input = action_input_line[action_input_line.find('{'):action_input_line.find('}')+1] if '{' in action_input_line else ''
                
                # Extract observation
                observation = step['content'].split('Observation:', 1)[1].split('\x1b[0m', 1)[0].strip() if 'Observation:' in step['content'] else ''

                # Format the section header
                current_info += f"Action: {tool_name}\n\n"
                current_info += f"Action Input: {action_input}\n\n"
                current_info += f"Observation: \n\n{observation}\n\n"

        self.collected_information.append(current_info)

    def parse_captured_output(self, captured_output: str, final_response: str) -> dict:
        """
        Parse the captured stdout to extract reasoning steps.
        """
        reasoning_history = {
            'steps': [],
            'final_response': final_response
        }
        
        lines = captured_output.split('\n')
        current_step = None
        
        for line in lines:
            if not line.strip():
                continue
                
            # Parse main step markers
            if line.strip().startswith(('Thought:', 'Action:', 'Observation:', 'Answer:')):
                step_type = line.split(':', 1)[0].strip()
                content = line.split(':', 1)[1].strip()
                
                current_step = {
                    'type': step_type,
                    'content': content
                }
                reasoning_history['steps'].append(current_step)
                
            # Append additional lines to current step
            elif current_step is not None:
                current_step['content'] += '\n' + line.strip()
        
        return reasoning_history

    def print_reasoning_process(self, reasoning_history: dict):
        """Pretty print the complete reasoning process."""

        if len(reasoning_history['steps']) > 0:
            print("\n=== ReAct Agent Reasoning Process ===\n")

        for i, step in enumerate(reasoning_history['steps'], 1):
            print(f"\nStep {i}: {step['type']}")
            print("-" * 50)
            print(step['content'])
            print()