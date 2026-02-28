# 🔭 Computational Astronomy Tutor

Your friendly AI companion for mastering computational astronomy! This interactive tutor makes learning astronomy through code both fun and effective.

## ✨ Quick Start Guide

### 🚀 Getting Started

1. **Grab the code**
```bash
git clone https://github.com/teaghan/computeastro-tutor.git
cd computeastro-tutor
```

2. **Get the course materials**
```bash
git clone https://github.com/tingyuansen/computeastro.git
```

3. **Set up your environment**
```bash
pip install -r requirements.txt
```

### 🔑 Configure Your API Keys

Set the relevant environment variables:
```bash
# Choose your preferred AI provider(s)
export OPENAI_API_KEY=your_api_key    # If using OpenAI
export GEMINI_API_KEY=your_api_key    # If using Gemini
export ANTHROPIC_API_KEY=your_api_key # If using Anthropic
export VOYAGE_API_KEY=your_api_key    # If using Anthropic
export PAPERTRAIL_PORT=your_port      # If using Papertrail (for logging)
```

### 🎮 Launch the Tutor
```bash
streamlit run main.py
```

## 🛠️ Customization Guide

### Easy Configuration
All customizable settings live in the [`config`](./config) directory, where you will find more detailed instructions.

📑 **What you can customize:**
- 🤖 AI Model Settings
  - LLM platform, temperature, and model behavior
  - Agent configurations
- 🎓 Teaching Parameters
  - Course content and teaching style
  - Tutorial assistance levels
  - Moderation guidelines
  - Response formatting

### 🎨 Interface Tweaks
Want to give the app your personal touch? Check out:
- [`main.py`](./main.py) - Landing page
- [`pages/`](./pages/) - Additional views

### 📤 Pushing Changes

Use our handy update script:
```bash
python misc/update_git.py
```

## 📚 Learn More

### 📝 Interactive Tutorials
Dive into our [notebooks](./notebooks) to understand the magic:
- [ReAct Agent Deep Dive](./notebooks/react.ipynb)

Want to peek under the hood? Check out the [agents](./agents) folder for the core logic!