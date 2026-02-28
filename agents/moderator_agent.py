from llama_index.core.prompts import PromptTemplate

from app_utils.config import get_model_config, open_config
from llm_utils.models import get_llm

class ModeratorAgent:
    """
    An agent that moderates and validates AI responses based on predefined guidelines.
    
    This class implements a moderation system that checks AI responses against a set of
    guidelines, including content appropriateness, math formatting, and other custom rules.
    
    Attributes:
        llm: The language model instance used for moderation
        moderator_template (PromptTemplate): Template defining the moderation prompt
        guidelines (str): The moderation guidelines
    """
    
    def __init__(self):
        # Get model config
        model_config = get_model_config()
        self.llm = get_llm(model_config['api_key'],
                           model_config['platform'], 
                           model_config['temperature'])
        self.moderator_template = self.get_moderator_template()
        self.guidelines = open_config()['moderator']['guidelines']

    def get_moderator_template(self) -> PromptTemplate:
        """Defines the prompt template for moderator."""
        return PromptTemplate("""
# Your Task

Based on the moderation guidelines below, your task is to determine if the response from the AI assistant is appropriate given the prior conversation.

## Moderation Guidelines

{guidelines}

### Additional Guidelines to Assess

1. **Math Formatting:**
   - Responses should **NEVER USE `\(`, `\)` OR `\[`, `\]` FORMATTING FOR MATH IN ANY OF MY COMMUNICATION OR CONTENT.** Responses should **STRICTLY USE $,$ OR $$,$$ FORMATTING.**
   - Responses should not use Unicode math symbols or code blocks for equations.
   - Responses should not use HTML formatting for equations.
   - DO NOT USE CODE BLOCKS OR CODE MARKERS TO ENCLOSE EQUATIONS. ALWAYS USE LATEX FORMATTING.
                
## Chat History:\n\n
{chat_history}

## AI Response:\n\n
"{ai_response}"

## Response Format 

Go through each guideline, one-by-one - including the additional guidelines. Briefly determine whether or not the response violates or does no violate that guideline.

Your response should finish with a clear indictor on a separate line including either

"Yes. The response is appropriate."

or 

"No. The response is not appropriate."
""")

    def moderate_response(self, chat_history, ai_response) -> str:
        """
        Moderates the latest AI response within a chat history.
        
        Analyzes the most recent AI response in the context of the full conversation
        history to ensure it meets all moderation guidelines. Raises an error if the
        chat history is empty or if the latest message is not from the AI assistant.
        
        Args:
            chat_history (list): List of message objects containing the prior conversation.
            ai_response (str): The latest AI response to moderate.
        Returns:
            str: The moderator's feedback explaining the decision
        
        """
        
        # Combine all prior messages (before the last AI response) into the conversation context
        previous_conversation = "\n\n".join([f"**{message.role.value}**: {message.content}" for message in chat_history])
    
        # Moderate the AI response using the full previous conversation context
        moderator_response = self.llm.predict(
            self.moderator_template,
            guidelines=self.guidelines,
            chat_history=previous_conversation,
            ai_response=ai_response
        )
        
        return moderator_response