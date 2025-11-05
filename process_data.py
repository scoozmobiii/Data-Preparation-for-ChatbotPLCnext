import os
import fitz  # PyMuPDF
import pandas as pd
import re
import json
from langchain_text_splitters import RecursiveCharacterTextSplitter
import argparse
import logging

# --- Setup ---
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')

# --- Constants ---
MIN_CHUNK_LENGTH = 50
HEADING_PATTERN = re.compile(r'^\s*\d+(\.\d+)*\s+[A-Z].*')

def convert_table_to_markdown(table_data):
    """Converts a list of lists into a Markdown table string."""
    markdown_str = ""
    if not table_data:
        return markdown_str
    header = [str(cell).replace('\n', ' ') if cell is not None else "" for cell in table_data[0]]
    markdown_str += "| " + " | ".join(header) + " |\n"
    markdown_str += "| " + " | ".join(["---"] * len(header)) + " |\n"
    for row in table_data[1:]:
        data_row = [str(cell).replace('\n', ' ') if cell is not None else "" for cell in row]
        markdown_str += "| " + " | ".join(data_row) + " |\n"
    return markdown_str

# *** MODIFIED FUNCTION WITH BETTER ERROR HANDLING ***
def extract_docs(pdf_folder, txt_folder):
    """
    Extracts content from PDF and TXT files, recognizing text blocks,
    headings, and tables to create a structured list of documents.
    """
    all_docs = []
    logging.info("--- Starting Process 1: Data Extraction (with Heading Context & Table Recognition) ---")

    logging.info(f"Processing PDF files from '{pdf_folder}'...")
    pdf_files = [f for f in os.listdir(pdf_folder) if f.lower().endswith('.pdf')]
    for filename in pdf_files:
        file_path = os.path.join(pdf_folder, filename)
        # We wrap the entire file processing in a try-except block
        try:
            doc = fitz.open(file_path) # This is where the error can happen
            document_title = doc.metadata.get('title', filename)
            if not document_title.strip(): document_title = filename

            current_heading = "Introduction / Summary"

            for page_num, page in enumerate(doc):
                current_page_number = page_num + 1
                if page_num == 0: continue
                if "table of contents" in page.get_text("text").lower(): continue

                blocks = page.get_text("blocks")
                page_prose_text = ""

                for block in blocks:
                    block_text = block[4].strip()
                    if not block_text: continue

                    if HEADING_PATTERN.match(block_text):
                        if page_prose_text:
                            all_docs.append({
                                'source': filename, 'raw_text': page_prose_text,
                                'page_number': current_page_number, 'document_title': document_title,
                                'content_type': 'prose', 'heading': current_heading
                            })
                            page_prose_text = ""

                        current_heading = re.sub(r'\s+', ' ', block_text)
                    else:
                        page_prose_text += block_text + "\n\n"

                if page_prose_text:
                    all_docs.append({
                        'source': filename, 'raw_text': page_prose_text,
                        'page_number': current_page_number, 'document_title': document_title,
                        'content_type': 'prose', 'heading': current_heading
                    })

                tables = page.find_tables()
                for table in tables:
                    if table.row_count > 1:
                        markdown_table = convert_table_to_markdown(table.extract())
                        if markdown_table:
                            all_docs.append({
                                'source': filename, 'raw_text': markdown_table,
                                'page_number': current_page_number, 'document_title': document_title,
                                'content_type': 'table', 'heading': current_heading
                            })
            doc.close()
        except Exception as e:
            # If any error occurs (including the MuPDF error), log it and skip to the next file
            logging.warning(f"Could not process file '{filename}'. Skipping. Reason: {e}")

    logging.info(f"Processing TXT files from '{txt_folder}'...")
    txt_files = [f for f in os.listdir(txt_folder) if f.lower().endswith('.txt')]
    for filename in txt_files:
        file_path = os.path.join(txt_folder, filename)
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                all_docs.append({
                    'source': filename, 'raw_text': f.read(),
                    'page_number': 0, 'document_title': filename,
                    'content_type': 'forum', 'heading': 'Forum Q&A'
                })
        except Exception as e:
            logging.error(f"Failed to process '{filename}': {e}")

    logging.info(f"Completed extraction. Found {len(all_docs)} total raw content blocks.")
    return pd.DataFrame(all_docs)

# ... (The rest of the file: clean_and_chunk, main remains the same) ...

def clean_and_chunk(df):
    """
    Cleans and chunks the extracted data, creating a final DataFrame
    ready for embedding.
    """
    logging.info("\n--- Starting Process 2: Cleaning and Chunking ---")
    df.dropna(subset=['raw_text'], inplace=True)
    df.drop_duplicates(subset=['raw_text'], inplace=True, keep='first')
    logging.info(f"After initial cleaning, {len(df)} unique content blocks remain.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=100, separators=["\n\n", "\n", ". ", ", ", " "]
    )
    all_chunks = []
    for index, row in df.iterrows():
        text = row['raw_text']
        content_type = row.get('content_type', 'prose')

        chunk_type = {"table": "pdf_table", "prose": "pdf_prose", "forum": "forum_qa"}.get(content_type)

        metadata = {
            "source": row['source'],
            "page_number": int(row['page_number']),
            "document_title": row['document_title'],
            "chunk_type": chunk_type,
            "heading": row.get('heading', 'General')
        }

        if chunk_type != "pdf_table":
            text = re.sub(r'.*\.{2,}\s*\d+\s*$', '', text, flags=re.MULTILINE)
            text = re.sub(r'phoenix contact.*', '', text, flags=re.IGNORECASE)
            text = text.lower()
            text = re.sub(r'page \d+ of \d+', '', text, flags=re.IGNORECASE)
            text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
            text = re.sub(r'http\S+', '', text)
            text = re.sub(r'\s+', ' ', text)

        text = text.strip()

        if len(text) < MIN_CHUNK_LENGTH: continue

        chunks = text_splitter.split_text(text)
        for chunk_content in chunks:
            clean_chunk = chunk_content.strip()
            if len(clean_chunk) >= MIN_CHUNK_LENGTH:
                all_chunks.append({'content': clean_chunk, 'metadata': metadata})

    logging.info(f"Generated {len(all_chunks)} high-quality chunks with heading context.")
    return pd.DataFrame(all_chunks)

def main():
    parser = argparse.ArgumentParser(description="Process technical documents to create a clean dataset for embedding.")
    parser.add_argument('--pdf-dir', type=str, default='data_pdf', help='The directory containing PDF files.')
    parser.add_argument('--txt-dir', type=str, default='forums_txt', help='The directory containing TXT forum files.')
    parser.add_argument('--output-csv', type=str, default='chunks_for_embedding.csv', help='The path for the output CSV file.')
    args = parser.parse_args()

    raw_df = extract_docs(pdf_folder=args.pdf_dir, txt_folder=args.txt_dir)

    if raw_df.empty:
        logging.warning("Process stopped: No data was extracted. Check input directories.")
        return

    final_df = clean_and_chunk(raw_df)

    if not final_df.empty:
        final_df['metadata'] = final_df['metadata'].apply(json.dumps)
        final_df.to_csv(args.output_csv, index=False, encoding='utf-8')
        logging.info("--- Process Complete! ---")
        logging.info(f"The file '{args.output_csv}' has been created successfully.")
    else:
        logging.warning("--- Process Complete! ---")
        logging.warning("No high-quality chunks were generated after cleaning and filtering.")

if __name__ == "__main__":
    main()