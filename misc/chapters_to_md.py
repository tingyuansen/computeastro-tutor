import re
import glob
import os
import argparse

def clean_markdown_content(content):
    # Clean up any streamlit-specific formatting while preserving LaTeX
    content = content.replace('\\\\', '\\')  # Fix double backslashes
    return content.strip()

def extract_markdown_content(file_path):
    content = []
    title = None
    
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    for line in lines:
        # Skip commented lines
        if line.strip().startswith('#'):
            continue
            
        # Extract title from st.title()
        title_match = re.search(r"st\.title\('([^']+)'\)", line)
        if title_match:
            title = title_match.group(1)
            continue
        
        # Extract markdown content
        markdown_match = re.search(r"st\.markdown\(r'''(.+?)'''\)", line)
        if markdown_match:
            markdown_content = markdown_match.group(1)
            if markdown_content:  # Only add non-empty content
                cleaned_content = clean_markdown_content(markdown_content)
                if cleaned_content:  # Only add if there's content after cleaning
                    content.append(cleaned_content)
    
    return title, content

def process_chapter_files(input_dir='computeastro/pages', output_dir='chapters'):
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all chapter Python files
    chapter_files = glob.glob(f'{input_dir}/chapter*.py')
    print(f"Found files: {chapter_files}")
    
    for file_path in sorted(chapter_files):
        # Extract chapter number and name
        base_name = os.path.basename(file_path)
        chapter_num = re.search(r'chapter_(\d+)', base_name).group(1)
        name_parts = base_name.replace('.py', '').split('_')
        chapter_name = ' '.join(name_parts[1:]).title()
        
        # Extract content
        title, content = extract_markdown_content(file_path)
        
        # Use extracted title if available, otherwise use filename-based title
        if title:
            header = f'# {title}'
        else:
            header = f'# chapter {chapter_num}: {chapter_name}'
        
        # Create markdown file
        chapter_name = chapter_name.replace(' ', '_')
        #output_file = f'{output_dir}/chapter_{chapter_num}_{chapter_name}.md'
        output_file = f'{output_dir}/{base_name.replace(".py", ".md")}'
        with open(output_file, 'w', encoding='utf-8') as f:
            # Write header
            f.write(f'{header}\n\n')
            
            # Write content with proper spacing
            for paragraph in content:
                f.write(f'{paragraph}\n\n')
        
        print(f'Created {output_file}')

def main():
    parser = argparse.ArgumentParser(description='Convert chapter Python files to Markdown')
    parser.add_argument('--input-dir', default='computeastro/pages', help='Directory containing chapter Python files')
    parser.add_argument('--output-dir', default='chapters', help='Directory to save Markdown files')
    
    args = parser.parse_args()
    process_chapter_files(args.input_dir, args.output_dir)

if __name__ == '__main__':
    main()