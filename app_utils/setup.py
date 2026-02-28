import os

# Define the paths
nltk_data_dir = os.path.abspath("../resources/nltk_data_dir/")
tiktoken_cache_dir = os.path.abspath("../resources/tiktoken_cache/")

class SetupEnvironment:
    def __init__(self):
        # Create directories if they don't exist
        os.makedirs(nltk_data_dir, exist_ok=True)
        os.makedirs(tiktoken_cache_dir, exist_ok=True)

        # Set environment variables
        os.environ["NLTK_DATA"] = nltk_data_dir
        os.environ["TIKTOKEN_CACHE_DIR"] = tiktoken_cache_dir

        self.download_completed = False

    def download(self):
        if self.download_completed:
            return

        import nltk
        nltk.data.path.clear()
        nltk.data.path.append(nltk_data_dir)

        # Download all necessary NLTK resources
        nltk.download("stopwords", download_dir=nltk_data_dir)
        nltk.download("punkt", download_dir=nltk_data_dir)
        nltk.download("punkt_tab", download_dir=nltk_data_dir)

        self.download_completed = True

setup_environment = SetupEnvironment()
setup_environment.download()
