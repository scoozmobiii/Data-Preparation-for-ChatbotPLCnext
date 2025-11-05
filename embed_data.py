import pandas as pd
import psycopg2
import hashlib
import json
from sentence_transformers import SentenceTransformer
from psycopg2.extras import execute_values
import argparse
import logging
import os
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s')
load_dotenv()
MODEL_NAME = 'paraphrase-multilingual-MiniLM-L12-v2'

def connect_to_db(dbname, user, password, host, port):
    """Connects to the PostgreSQL Database with robust error handling."""
    try:
        conn = psycopg2.connect(
            dbname=dbname,
            user=user,
            password=password,
            host=host,
            port=port
        )
        return conn
    except psycopg2.OperationalError as e:
        logging.error(f"DATABASE CONNECTION FAILED: {e}")
        logging.error("  - Is the Docker container running? (Hint: Run 'docker compose up -d')")
        logging.error(f"  - Are the connection details in your .env file correct for host '{host}'?")
        return None

def main():
    parser = argparse.ArgumentParser(description="Create and store embeddings for the processed chunks.")
    parser.add_argument('--input-csv', type=str, default='chunks_for_embedding.csv', help='The path to the input CSV file.')
    parser.add_argument('--db-name', type=str, default=os.getenv("DB_NAME"), help='PostgreSQL database name.')
    parser.add_argument('--db-user', type=str, default=os.getenv("DB_USER"), help='PostgreSQL user.')
    parser.add_argument('--db-pass', type=str, default=os.getenv("DB_PASSWORD"), help='PostgreSQL password.')
    parser.add_argument('--db-host', type=str, default=os.getenv("DB_HOST"), help='PostgreSQL host.')
    parser.add_argument('--db-port', type=str, default=os.getenv("DB_PORT"), help='PostgreSQL port.')
    args = parser.parse_args()

    logging.info("--- Starting Process 3: Creating and Storing Embeddings ---")

    try:
        df = pd.read_csv(args.input_csv)
        def safe_json_loads(s):
            try:
                return json.loads(s) if isinstance(s, str) else s
            except (json.JSONDecodeError, TypeError):
                return {} 
        df['metadata'] = df['metadata'].apply(safe_json_loads)
        logging.info(f"Successfully loaded {len(df)} chunks from '{args.input_csv}'")
    except FileNotFoundError:
        logging.error(f"Input file not found: '{args.input_csv}'!")
        logging.error("Please run the 'process_data.py' script first to generate the file.")
        return
    
    logging.info(f"Loading AI Model: '{MODEL_NAME}'...")
    model = SentenceTransformer(MODEL_NAME)
    logging.info("AI Model loaded successfully.")

    conn = connect_to_db(
        dbname=args.db_name, user=args.db_user, password=args.db_pass,
        host=args.db_host, port=args.db_port
    )
    if conn is None:
        return 

    cur = conn.cursor()
    
    logging.info("Generating vector embeddings with dynamic instructions...")
    texts_to_embed = []
    for index, row in df.iterrows():
        content = row['content']
        metadata = row.get('metadata', {})
        if metadata.get('chunk_type') == 'forum_qa':
            instruction = "Represent this forum question and answer for search: "
        elif metadata.get('chunk_type') == 'pdf_table':
            instruction = "Represent this technical data table for search: "
        else:
            instruction = "Represent this technical documentation paragraph for search: "
        texts_to_embed.append(instruction + content)

    embeddings = model.encode(texts_to_embed, show_progress_bar=True)
    logging.info("All vector embeddings have been generated.")
    
    logging.info("Preparing data for batch insert...")
    data_to_insert = []
    for index, row in df.iterrows():
        content = row['content']
        metadata = row.get('metadata', {})
        embedding = embeddings[index].tolist()
        metadata['word_count'] = len(content.split())
        metadata['char_count'] = len(content)
        
        content_hash = hashlib.sha256(content.encode()).hexdigest()
        metadata_json = json.dumps(metadata)
        
        data_to_insert.append((content, embedding, content_hash, metadata_json))
    
    logging.info(f"Saving {len(data_to_insert)} chunks to PostgreSQL (skipping duplicates)...")
    try:
        execute_values(
            cur,
            """
            INSERT INTO plcnext_docs (content, embedding, hash, metadata) 
            VALUES %s 
            ON CONFLICT (hash) DO NOTHING
            """,
            data_to_insert,
            template=None,
            page_size=1000 
        )
        conn.commit()
        successful_inserts = cur.rowcount
        
        logging.info("--- Process 3 Complete! ---")
        logging.info(f"Successfully inserted {successful_inserts} new chunks into the database.")
        logging.info(f"{len(data_to_insert) - successful_inserts} chunks were skipped as they already exist.")

    except Exception as e:
        logging.error(f"Error during database batch insert: {e}")
        conn.rollback() 
    finally:
        cur.close()
        conn.close()
        logging.info("Database connection closed.")

if __name__ == "__main__":
    main()