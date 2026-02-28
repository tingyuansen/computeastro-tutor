import streamlit as st

import os
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.gemini import Gemini
from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.llms.anthropic import Anthropic
from llama_index.embeddings.voyageai import VoyageEmbedding

@st.cache_resource
def get_llm(api_key, platform='gemini', temperature=0.1):
    if platform == 'gemini':
        model_name = 'models/gemini-2.0-flash-001'#-exp'
        return Gemini(model=model_name, temperature=temperature, api_key=api_key)
    elif platform == 'openai':
        model_name = 'gpt-4o-mini'
        return OpenAI(model=model_name, temperature=temperature, api_key=api_key)
    elif platform == 'anthropic':
        model_name = 'claude-3-5-haiku-20241022'
        return Anthropic(model=model_name, temperature=temperature, api_key=api_key)
    else:
        raise ValueError(f"Invalid platform: {platform}")

@st.cache_resource
def get_embed(api_key, platform='gemini'):

    if platform == 'gemini':
        model_name = 'models/text-embedding-004'
        return GeminiEmbedding(model_name=model_name, api_key=api_key)
    elif platform == 'openai':
        model_name = 'text-embedding-3-small'
        return OpenAIEmbedding(model=model_name, api_key=api_key)
    elif platform == 'anthropic':
        model_name = 'voyage-3'
        return VoyageEmbedding(model_name=model_name, voyage_api_key=os.environ["VOYAGE_API_KEY"])
    elif platform == 'deepseek':
        model_name = 'voyage-code-3'
        return VoyageEmbedding(model_name=model_name, voyage_api_key=os.environ["VOYAGE_API_KEY"])
    else:
        raise ValueError(f"Invalid platform: {platform}")