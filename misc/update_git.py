import os
import subprocess
import sys
file_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(file_dir))
from agents.react_agent import AstroReActAgent
from app_utils.unzip_paper_chroma import ensure_sqlite_file

# Change to computeastro directory and pull changes
#os.chdir('computeastro')
#os.system('git pull')
#os.chdir('..')

# Update chapter and tutorial markdown files
#os.system(f'{sys.executable} misc/chapters_to_md.py --input-dir {file_dir}/../computeastro/pages --output-dir {file_dir}/../chapters')
##os.system(f'{sys.executable} misc/tutorials_to_md.py --input-dir {file_dir}/../computeastro/pages --output-dir {file_dir}/../tutorials')
#os.system(f'{sys.executable} misc/nb_to_md.py tutorials-raw/* tutorials/')
#os.system(f'{sys.executable} misc/papers_to_md.py --input-dir {file_dir}/../papers-raw --output-dir {file_dir}/../papers')

ensure_sqlite_file()

# Check if there are any changes in the knowledge files
#result = subprocess.run(['git', 'diff', '--name-only', 'chapters/', 'tutorials/', 'lectures/'], capture_output=True, text=True)
#changed_files = result.stdout.strip()

# Initialize agent with conditional resets
#reset_lecture = any('lecture' in file.lower() for file in changed_files.split('\n') if file)
#reset_chapter = any('chapter' in file.lower() for file in changed_files.split('\n') if file)
#reset_tutorial = any('tutorial' in file.lower() for file in changed_files.split('\n') if file)
#print(changed_files, reset_chapter, reset_tutorial)
reset_lecture = True
reset_tutorial = True
reset_chapter = False
reset_paper = False

print('Rewriting embeddings...')
astro_agent = AstroReActAgent(reset_lecture_index=reset_lecture,
                            reset_chapter_index=reset_chapter,
                            reset_tutorial_index=reset_tutorial,
                            reset_paper_index=reset_paper)

print("Updating github...")
# Make git updates
#os.system('git add lectures/*tex')
os.system('git add chapters/*md')
os.system('git add tutorials/*md')
os.system('git add tutorials/*png')
#os.system('git add papers/*md')
os.system('git add app_utils/*py')
os.system('git add agents/*py')
os.system('git add pages/*py')
os.system('git add llm_utils/*py')
os.system('git add main.py')
os.system('git add requirements.txt')
os.system('git add misc/*py')
os.system('git add config/*txt')
os.system('git add config/*yaml')
#os.system('git add gemini-lectures/*')
os.system('git add gemini-chapters/*')
os.system('git add gemini-tutorials/*')
os.system('git add gemini-papers/**/*')
os.system('git add gemini-textbooks/*')
os.system('git add gemini-lectures/*')
#os.system('git add openai-chapters/*')
#os.system('git add openai-tutorials/*')
#os.system('git add openai-papers/*')
#os.system('git add anthropic-chapters/*')
#os.system('git add anthropic-tutorials/*')
#os.system('git add anthropic-papers/*')
os.system('git rm $(git ls-files --deleted)')
os.system('git commit -m "Overall update"')
os.system('git push')
print("Changes committed and pushed successfully.")

# Run streamlit app
print("Starting Streamlit app...")
os.system('streamlit run main.py')
