import yaml
import os

def open_config(config_dir="../config"):
    """
    Loads all configuration files from the config directory into a nested dictionary.
    
    Args:
        config_dir (str): Path to the configuration directory
    
    Returns:
        dict: Nested dictionary containing all configuration data
    
    Raises:
        FileNotFoundError: If the configuration directory is not found
    """
    config_dir = os.path.join(os.path.dirname(__file__), config_dir)
    if not os.path.exists(config_dir):
        raise FileNotFoundError(f"Configuration directory not found: {config_dir}")
    
    config = {}
    
    # Process all files in the config directory
    for filename in os.listdir(config_dir):
        filepath = os.path.join(config_dir, filename)
        if not os.path.isfile(filepath):
            continue
            
        # Get the base name without extension
        name, ext = os.path.splitext(filename)
        
        # Split name into parts for nested dict (e.g., 'questions_examples' -> ['questions', 'examples'])
        dict_keys = name.split('_')
        
        # Load the file based on its extension
        if ext.lower() == '.yaml':
            with open(filepath, 'r') as file:
                data = yaml.safe_load(file)
        elif ext.lower() == '.txt':
            with open(filepath, 'r') as file:
                data = file.read()
        else:
            continue
            
        # Create nested dictionary structure
        current_level = config
        for key in dict_keys[:-1]:
            if key not in current_level:
                current_level[key] = {}
            current_level = current_level[key]
        current_level[dict_keys[-1]] = data
    
    return config

def get_api_key(service):
    """
    Fetches the API key for a given service, first checking environment variables,
    then falling back to the YAML configuration file.

    Args:
        service (str): The name of the service whose API key is needed ('openai' or 'youtube').
        config_path (str): Path to the YAML configuration file.

    Returns:
        str: The API key for the specified service.

    Raises:
        KeyError: If the service is not found in either environment variables or configuration.
    """
    # Check environment variables first
    if service == "openai":
        env_key = os.getenv("OPENAI_API_KEY")
        if env_key:
            return env_key
        else:
            raise KeyError("'OPENAI_API_KEY' not found in environment variables.")
    elif service == "gemini":
        env_key = os.getenv("GEMINI_API_KEY")
        if env_key:
            return env_key
        else:
            raise KeyError("'GEMINI_API_KEY' not found in environment variables.")
    elif service == "anthropic":
        env_key = os.getenv("ANTHROPIC_API_KEY")
        if env_key:
            return env_key
        else:
            raise KeyError("'ANTHROPIC_API_KEY' not found in environment variables.")
    
def get_model_config(config_dir="../config"):
    """
    """
    config = open_config(config_dir)
    api_key = get_api_key(config["llm"]["platform"])

    return {'platform': config["llm"]["platform"], 
            'api_key': api_key,
            'temperature': config["llm"]["temperature"]}