import pandas as pd
import subprocess
import logging
import re
import yaml
import hashlib
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from pinecone import Pinecone
from extract_recipe import normalize_url
import requests

with open(Path(__file__).resolve().parent / "config" / "config.yaml") as f:
    cfg = yaml.safe_load(f)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def extract_recipe_pipeline(linux_commands):
    """
    Pipeline to extract recipes from the source code in bulk.
    """
    for command in linux_commands:
        try:
            subprocess.run(command, shell=True, capture_output=True, text=True)
            logging.info(f"Successfully executed command: {command}")
        except requests.exceptions.HTTPError as e:
            logging.error(f"HTTP error occurred: {e}")

    logging.info("Recipe extraction pipeline completed.")

def parse_recipe_csv(csv):
    """
    Parse the CSV file containing recipe data.
    
    Args:
        csv (str): Path to the CSV file.
        
    Returns:
        list: A list of parsed recipes.
    """
    recipes = pd.read_csv(csv)
    recipes = recipes.dropna(subset=['Link', 'Name'])

    # Guard: skip recipes whose vectors are already in Pinecone
    done = already_upserted(recipes['Link'].tolist())
    logging.info(f"Skipping {len(done)} recipe(s) already in Pinecone")
    recipes = recipes[~recipes['Link'].isin(done)]

    recipes["Name"] = recipes["Name"].apply(lambda x: clean_name(x))
    recipes["Linux_Command"] = recipes.apply(lambda x: linux_script(x['Link'], x['Name']), axis=1)

    # Add json file extension to the recipe names for later embedding
    recipes["Name"] = recipes["Name"].apply(lambda x: name_jsons(x))
    return recipes['Linux_Command'].tolist(), recipes['Name'].tolist()


def recipe_overview_id(link):
    """
    The Pinecone id extract_recipe.py gives a recipe's overview chunk, computed from the link
    alone (no scraping). Every successfully upserted recipe has this chunk.

    Args:
        link (str): The recipe URL.

    Returns:
        str: e.g. "9dba706dd585#overview"
    """
    return hashlib.sha1(normalize_url(link).encode()).hexdigest()[:12] + "#overview"




def already_upserted(links, index_name="real-index"):
    """
    Find which recipe links already have vectors in Pinecone.

    Args:
        links (list): Recipe URLs.
        index_name (str): The Pinecone index to check.

    Returns:
        set: The links whose recipe is already in the index. Empty if Pinecone can't be reached,
        so the pipeline still runs (re-upserting the same ids only overwrites, never duplicates).
    """
    try:
        load_dotenv(Path(__file__).resolve().parent / "config" / ".env")
        index = Pinecone(api_key=os.getenv("PINECONE_API_KEY")).Index(index_name)
        ids = {link: recipe_overview_id(link) for link in links}
        id_list = list(ids.values())
        found = set()
        for i in range(0, len(id_list), 100):  # fetch in batches
            found |= set(index.fetch(ids=id_list[i:i + 100]).vectors)
    except Exception as e:
        logging.warning(f"Could not check Pinecone for existing recipes, processing all: {e}")
        return set()
    return {link for link, vid in ids.items() if vid in found}


def clean_name(name):
    """
    Clean the recipe name by removing unwanted characters.
    
    Args:
        name (str): The original recipe name.
        
    Returns:
        str: The cleaned recipe name.
    """
    return re.sub(r'[^a-zA-Z_]', '_', name.strip()).lower()

def linux_script(x, y):
    """
    Args:
        x (str): The input link path to recipe.
        y (str): The output file name.
    Returns:
        str: A Linux command to activate the extract_recipe.py script with the given parameters.
    Linux script to activate the extract_recipe file.
    """
    return f"python extract_recipe.py {x} --chunks > {y}.json"

def name_jsons(y):
    """
    Args:
        y (str): The output file name.
    Returns:
        str: The cleaned output file name with .json extension.
    """
    return f"{y}.json"

def upsert_jsons(json_files):
    """
    Pipeline to embed and upsertJSON files using the embed_chunks.py script, 
    sending them to the vector database.
    
    Args:
        json_files (list): A list of JSON file paths to be embedded.
    """
    # Guard: read each file's recipe URL from its chunk metadata, then skip the ones already in Pinecone
    links = {}
    for json_file in json_files:
        try:
            chunks = json.loads(Path(json_file).read_text(encoding="utf-8"))
            links[json_file] = chunks[0].get("metadata", {}).get("url")
        except (OSError, ValueError, IndexError, KeyError, AttributeError, TypeError):
            # Failed extractions leave a missing, empty, or chunk-less file behind
            logging.error(f"Skipping {json_file}: missing, empty, or has no chunks")
    done = already_upserted([link for link in links.values() if link])

    for json_file, link in links.items():
        if link in done:
            logging.info(f"Skipping {json_file}: already in Pinecone")
            continue
        result = subprocess.run(f"python embed_chunks.py {json_file} --upsert --no-save", shell=True, capture_output=True, text=True)
        if result.returncode != 0:
            logging.error(f"Error embedding JSON file: {json_file}")
            logging.error(f"Error message: {result.stderr}")
        else:
            logging.info(f"Successfully embedded and upserted JSON file: {json_file}")

    logging.info("Embedding JSON files completed.")



# Should I be activating a linux script to run this pipeline? aka linux script activates extract_recipe.py

if __name__ == "__main__":
    # Example usage
    csv_file = cfg['paths']['recipe_csv']
    linux_commands, json_files = parse_recipe_csv(csv_file)
    extract_recipe_pipeline(linux_commands)
    upsert_jsons(json_files)