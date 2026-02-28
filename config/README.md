# Configuration Guide

This directory contains the configuration files that control how the Computational Astronomy Teaching Assistant operates. Below are instructions for each configuration file.

## Configuration Files

### LLM Settings ([llm.yaml](llm.yaml))
- Adjust the AI model parameters:
  - `platform`: The AI platform to use (`gemini`, `openai`, or `anthropic`)
  - `temperature`: Controls randomness (0.0-1.0)

### Instruction Files
These files define the core behavior and capabilities of the teaching assistant:

- [chapters_instructions.txt](chapters_instructions.txt): Guidelines for providing theoretical explanations and academic support
- [tutorials_instructions.txt](tutorials_instructions.txt): Instructions for code assistance and practical implementation help
- [react_prompt.txt](react_prompt.txt): Defines the AI's interaction format and available tools
- [react_system.txt](react_system.txt): Contains course materials and curriculum structure
- [moderator_guidelines.txt](moderator_guidelines.txt): Rules for content moderation and quality control

## Key Features

The configuration files work together to create a teaching assistant that:
- Provides technically accurate explanations
- Guides students without giving direct answers
- Balances theoretical and practical knowledge
- Maintains academic rigor while being approachable
- Uses appropriate mathematical notation ($...$)
- References course materials systematically

> ⚠️ **Important**: When editing these files, maintain the existing format, structure, and style. **Especially regarding the react_prompt.txt file, which has a very specific format.**