import os
import streamlit as st

from llama_index.core.llms import ChatMessage
from llama_index.core.chat_engine.types import ChatMode
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

from app_utils.config import get_model_config, open_config
from llm_utils.models import get_embed, get_llm

from app_utils.logging import setup_papertrail_logging
logger = setup_papertrail_logging()

class RAGAgent:
    """
    A RAG (Retrieval-Augmented Generation) agent that uses an LLM to generate responses
    based on knowledge content.

    Attributes:
        system_prompt (str): The system prompt to guide the LLM's behavior.
        chat_engine (object): The RAG chat engine for retrieving and generating responses.
    """

    def __init__(self, system_prompt,
                 index_name, knowledge_dir, 
                 reset_index=False, similarity_top_k=3, index_dir=None):
        """
        Initializes the RAGAgent instance.

        Args:
            system_prompt (str): The system prompt to guide the LLM's behavior.
            index_name (str, optional): Name of the index to use.
            knowledge_dir (str, optional): Directory containing knowledge base.
            reset_index (bool, optional): Whether to reindex the knowledge base. Defaults to False.
        """
        self.system_prompt = system_prompt
        self.chat_engine = get_rag_engine_local(index_name, knowledge_dir, 
                                                delete_index=reset_index, 
                                                similarity_top_k=similarity_top_k, 
                                                index_dir=index_dir)

    def get_response(self, prompt: str, domain='https://computeastro.streamlit.app/') -> tuple[str, str]:
        """
        Sends the prompt to the LLM and generates a response.

        Args:
            prompt (str): The prompt to send to the LLM.
        Returns:
            tuple[str, str]: A tuple containing (response, source_files_string)
        """

        message_history = [ChatMessage(role="system", content=self.system_prompt)]
        response = self.chat_engine.chat(prompt, message_history)
        
        # Join file names into a single string
        if domain is None:
            file_names = []
        elif 'Bishop' in domain:
            file_names = []
            for node in response.source_nodes:
                fn = node.metadata['file_name'].replace(".pdf", "").replace("_", "").lower()
                fn = fn.split('chapter')
                fn = fn[0] + ' Chapter ' + fn[1]
                fn = fn.title()
                print(fn)
                file_names.append(f'({fn})[{domain}]')
        elif 'astroml' in domain.lower():
            file_names = [f'(AstroML: Machine Learning for Astronomy)[{domain}]']
            for node in response.source_nodes:
                fn = node.metadata['file_name'].replace('.pdf', '').replace("_", "").lower()
                fn = fn.split('chapter')
                fn = fn[0] + ' Chapter ' + fn[1]
                fn = fn.title()
                print(fn)
                file_names.append(f'({fn})[https://press.princeton.edu/books/hardcover/9780691198309/statistics-data-mining-and-machine-learning-in-astronomy-pdf]')
        elif 'arxiv' in domain:
            file_names = []
            for node in response.source_nodes:
                fn = node.metadata['file_name'].replace('.md', '').lower()
                if 'astro-ph' in fn:
                    fn = 'astro-ph/'+fn.split('-')[-1]
                file_names.append(domain +fn)
        elif 'asc.ohio-state.edu' in domain:
            file_names = [domain + node.metadata['file_name'].replace('.tex', '.pdf') for node in response.source_nodes]
        elif 'tutorial' in domain:
            file_names = ['comp-astro-tutor.streamlit.app/tutorials?file=' + node.metadata['file_name'].replace('.md', '') for node in response.source_nodes]
        else:
            file_names = [domain + node.metadata['file_name'].replace('.md', '').lower() for node in response.source_nodes]
        file_names = f'Supporting resources:\n\n- {"\n- ".join(file_names)}'

        return response.response, file_names
    
def create_system_prompt(config_name):
    return f'''## Your Task

{open_config()[config_name]['instructions']}'''

@st.cache_resource
def get_document_index_local(index_name, llm_api_key, knowledge_file_paths, platform='gemini', index_dir=None):
    
    # Initialize the embedding model
    embedding_model = get_embed(llm_api_key, platform)
    
    # Initialize ChromaDB client
    if index_dir is None:
        index_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Get parent directory of script
    db = chromadb.PersistentClient(path=os.path.join(index_dir, f"{index_name}"))
    
    # Get or create collection
    chroma_collection = db.get_or_create_collection(index_name)
    
    # Set up vector store
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    
    # Check if collection is empty (new index needed)
    if len(chroma_collection.get()['ids']) == 0:
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        # Load and index documents
        documents = SimpleDirectoryReader(input_files=knowledge_file_paths, recursive=True).load_data()
        return VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            embed_model=embedding_model
        )
    
    # Load existing index
    return VectorStoreIndex.from_vector_store(
        vector_store,
        embed_model=embedding_model
    )

def delete_local_embeddings(index_name):
    """Delete the local ChromaDB embeddings for the given index name."""
    import shutil
    index_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Get parent directory of script
    chroma_path = os.path.join(index_dir, f"{index_name}")
    if os.path.exists(chroma_path):
        shutil.rmtree(chroma_path)

@st.cache_resource
def get_rag_engine_local(index_name, knowledge_dir, delete_index=False, similarity_top_k=3, index_dir=None, skip_png=True):
    """
    Creates a RAG chat engine using local ChromaDB storage.
    
    Args:
        index_name (str): Name of the index/collection to use
        knowledge_dir (str): Directory containing knowledge base files
        delete_index (bool): Whether to delete and rebuild the index
        index_dir (str): Directory to store the index
    """
    # Get model config
    model_config = get_model_config()
    llm = get_llm(model_config['api_key'],
                  model_config['platform'], 
                  model_config['temperature'])

    if delete_index:
        delete_local_embeddings(index_name)

    # Get list of knowledge files
    try:
        knowledge_file_paths = [os.path.join(knowledge_dir, filename) 
                            for filename in os.listdir(knowledge_dir)]
        if skip_png:
            knowledge_file_paths = [path for path in knowledge_file_paths if not path.endswith('.png')]
    except FileNotFoundError:
        #logger.warning(f"Knowledge directory not found: {knowledge_dir}")
        knowledge_file_paths = []
    
    # Create or load index
    index = get_document_index_local(index_name, 
                                   model_config['api_key'], 
                                   knowledge_file_paths, 
                                   platform=model_config['platform'], 
                                   index_dir=index_dir)

    # Create chat engine
    chat_engine = index.as_chat_engine(
        chat_mode=ChatMode.CONTEXT, 
        llm=llm,
        similarity_top_k=similarity_top_k
    )
    
    return chat_engine