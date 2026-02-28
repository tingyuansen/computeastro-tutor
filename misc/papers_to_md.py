import pandas as pd
import os
import argparse

def process_paper_summaries(data_dir, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    summary_dir = os.path.join(data_dir, 'relevant_papers')

    csv_files = [file for file in os.listdir(data_dir) if file.endswith('.csv')]
    techniques = [file.split('relevant_papers')[1].replace('_', '-')[1:-4] for file in csv_files]

    print('Techniques:')
    for technique in techniques:
        print('  - ' + technique)

    for technique, csv_file in zip(techniques, csv_files):
        papers = pd.read_csv(os.path.join(data_dir, csv_file))
        paper_dir = os.path.join(summary_dir, csv_file[:-4])
        save_dir = os.path.join(output_dir, technique)
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        for file in os.listdir(paper_dir):
            if file.endswith('.json'):
                arxiv_id = file.split('_')[0]
                # Create markdown file
                with open(os.path.join(save_dir, arxiv_id + '.md'), 'w') as f_out:
                    # Read the JSON file as a plain string/value first
                    with open(os.path.join(paper_dir, file), 'r') as f_in:
                        summary_text = pd.read_json(f_in, typ='series')

                    # Find all papers with the same arxiv_id
                    papers_with_arxiv_id = papers[papers['arxiv_id'] == arxiv_id]

                    # Write summary to markdown file
                    for key, value in summary_text.items():
                        key = key.replace('_', ' ')
                        key = key.capitalize()
                        f_out.write(f'{key}: \n{value}\n\n')

                    # Format the arxiv link
                    if 'astro-ph' in arxiv_id:
                        arxiv_id = 'astro-ph/'+arxiv_id.split('-')[-1]
                    f_out.write(f'Arxiv link: https://arxiv.org/abs/{arxiv_id}\n\n')

                    # Format concepts and classes as markdown table
                    f_out.write('\n\n| Concept | Class |\n')
                    f_out.write('| --- | --- |\n')
                    for concept, cl in zip(papers_with_arxiv_id['concept'], papers_with_arxiv_id['class']):
                        f_out.write(f'| {concept} | {cl} |\n')

def main():
    parser = argparse.ArgumentParser(description='Convert paper summary JSON and CSV files to Markdown')
    parser.add_argument('--input-dir', default='papers-raw', help='Directory containing paper summary JSON and CSV files')
    parser.add_argument('--output-dir', default='papers', help='Directory to save Markdown files')
    
    args = parser.parse_args()
    process_paper_summaries(args.input_dir, args.output_dir)

if __name__ == '__main__':
    main()