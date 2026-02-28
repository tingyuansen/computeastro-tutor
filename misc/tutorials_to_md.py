import re
import glob
import os
import argparse

def clean_markdown_content(content):
    """Extract and clean markdown content from st.markdown() calls."""
    title = ""
    markdown_blocks = []
    
    # Pattern to match st.markdown() calls
    markdown_pattern = r"st\.markdown\(r'''(.*?)'''\)"
    matches = re.finditer(markdown_pattern, str(content), re.DOTALL)
    
    for match in matches:
        cleaned_content = match.group(1).strip()
        
        # If this is the first markdown block and contains a #, treat it as title
        if not title and cleaned_content.startswith('#'):
            title = cleaned_content.split('\n')[0].replace('#', '').strip()
        else:
            markdown_blocks.append(cleaned_content)
    
    return title, markdown_blocks

def process_tutorial_files(input_dir='computeastro/pages', output_dir='tutorials'):
    """Process tutorial Python files and convert them to Markdown."""
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all tutorial Python files
    #tutorial_files = glob.glob(f'{input_dir}/tutorial[0-9]*.py')
    tutorial_files = glob.glob(f'{input_dir}/tutorial*.py')
    
    for file_path in tutorial_files:
        print(f"Processing {file_path}...")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Extract title and markdown content
        title, markdown_blocks = clean_markdown_content(content)
        
        # Extract code blocks
        code_pattern = r"st\.code\('''(.*?)'''"
        code_blocks = list(re.finditer(code_pattern, content, re.DOTALL))
        
        # Create output filename
        base_name = os.path.splitext(os.path.basename(file_path))[0]
        base_name = base_name.replace(' ', '_')
        output_file = os.path.join(output_dir, f"{base_name}.md")
        
        print(f"Writing to {output_file}...")
        
        # Write to markdown file
        with open(output_file, 'w', encoding='utf-8') as f:
            # Write title
            if title:
                f.write(f"# {title}\n\n")
            
            # Interleave markdown and code blocks
            markdown_idx = 0
            code_idx = 0
            
            while markdown_idx < len(markdown_blocks) or code_idx < len(code_blocks):
                # Write markdown block if available
                if markdown_idx < len(markdown_blocks):
                    f.write(f"{markdown_blocks[markdown_idx]}\n\n")
                    markdown_idx += 1
                
                # Write code block if available
                if code_idx < len(code_blocks):
                    code = code_blocks[code_idx].group(1).strip()
                    f.write(f"```python\n{code}\n```\n\n")
                    code_idx += 1

def main():
    parser = argparse.ArgumentParser(description='Convert tutorial Python files to Markdown')
    parser.add_argument('--input-dir', default='computeastro/pages', help='Input directory containing Python files')
    parser.add_argument('--output-dir', default='tutorials', help='Output directory for Markdown files')
    
    args = parser.parse_args()
    process_tutorial_files(args.input_dir, args.output_dir)

if __name__ == '__main__':
    main()