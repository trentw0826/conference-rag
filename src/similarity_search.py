"""
Semantic Similarity Search for Conference Talks

This script performs similarity searches on conference talk embeddings
to find the most relevant content for given questions.
"""

import pandas as pd
import numpy as np
import ast
import os
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity
import json

# Load configuration
config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.json")
with open(config_path) as config:
    openaiKey = json.load(config)["openaiKey"]

# Initialize OpenAI client
client = OpenAI(api_key=openaiKey)


def load_embeddings_file(file_path):
    """Load a CSV file with embeddings and convert string embeddings to numpy arrays."""
    print(f"    Loading {file_path}...")
    df = pd.read_csv(file_path)

    # Parse embeddings more efficiently
    embeddings = []
    for idx, emb_str in enumerate(df["embedding"]):
        try:
            embeddings.append(np.array(ast.literal_eval(emb_str)))
        except Exception as e:
            print(f"      Warning: Error parsing embedding at row {idx}: {e}")
            embeddings.append(None)

    df["embedding"] = embeddings
    # Remove any rows with None embeddings
    df = df[df["embedding"].notna()]
    print(f"    Loaded {len(df)} records")
    return df


def generate_free_embedding(text):
    """Generate embedding using free SentenceTransformer model."""
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embedding = model.encode([text], normalize_embeddings=True)[0]
    return embedding


def generate_openai_embedding(text):
    """Generate embedding using OpenAI API."""
    text = text.replace("\n", " ")
    response = client.embeddings.create(input=[text], model="text-embedding-3-small")
    return np.array(response.data[0].embedding)


def find_top_similar(query_embedding, df, top_k=3):
    """
    Find the top K most similar items to the query embedding.

    Args:
        query_embedding: numpy array of the query embedding
        df: DataFrame with 'embedding' column
        top_k: number of top results to return

    Returns:
        DataFrame with top K most similar items and their similarity scores
    """
    # Stack all embeddings into a matrix
    embeddings_matrix = np.vstack(df["embedding"].values)

    # Compute cosine similarity
    similarities = cosine_similarity([query_embedding], embeddings_matrix)[0]

    # Get top K indices
    top_indices = np.argsort(similarities)[-top_k:][::-1]

    # Create result dataframe
    result_df = df.iloc[top_indices].copy()
    result_df["similarity_score"] = similarities[top_indices]

    return result_df


def search_question(question, data_dir):
    """
    Search for the most similar content to a question across all datasets.

    Args:
        question: The question string to search for
        data_dir: Path to the data directory

    Returns:
        Dictionary with results for each embedding type and dataset
    """
    results = {"question": question, "free": {}, "openai": {}}

    # Generate embeddings for the question
    print(f"\nGenerating embeddings for question: '{question}'")
    free_embedding = generate_free_embedding(question)
    openai_embedding = generate_openai_embedding(question)

    # Define file paths
    datasets = {
        "talks": ("free/free_talks.csv", "openai/openai_talks.csv"),
        "paragraphs": ("free/free_paragraphs.csv", "openai/openai_paragraphs.csv"),
        "clusters": ("free_3_clusters.csv", "openai_3_clusters.csv"),
    }

    # Search each dataset
    for dataset_name, (free_file, openai_file) in datasets.items():
        print(f"  Searching {dataset_name}...")

        # Free embeddings search
        free_path = os.path.join(data_dir, free_file)
        if os.path.exists(free_path):
            df_free = load_embeddings_file(free_path)
            results["free"][dataset_name] = find_top_similar(
                free_embedding, df_free, top_k=3
            )

        # OpenAI embeddings search
        openai_path = os.path.join(data_dir, openai_file)
        if os.path.exists(openai_path):
            df_openai = load_embeddings_file(openai_path)
            results["openai"][dataset_name] = find_top_similar(
                openai_embedding, df_openai, top_k=3
            )

    return results


def display_result(result_df, dataset_name, embedding_type, rank):
    """Display a single search result in a readable format."""
    row = result_df.iloc[rank]
    print(f"    [{rank + 1}] {row['title']}")
    print(f"        Speaker: {row['speaker']}")
    print(f"        Conference: {row['season']} {row['year']}")
    print(f"        Similarity Score: {row['similarity_score']:.4f}")

    # Show preview of text
    if "text" in row:
        text = row["text"]
        if isinstance(text, str):
            preview = text[:200] + "..." if len(text) > 200 else text
        else:
            # Handle list of texts (for clusters)
            preview = str(text)[:200] + "..." if len(str(text)) > 200 else str(text)
        print(f"        Preview: {preview}")
    print()


def display_results(results):
    """Display all search results in a readable format."""
    print("\n" + "=" * 80)
    print(f"QUESTION: {results['question']}")
    print("=" * 80)

    for embedding_type in ["free", "openai"]:
        print(f"\n{'─'*80}")
        print(f"{embedding_type.upper()} EMBEDDINGS")
        print(f"{'─'*80}")

        for dataset_name in ["talks", "paragraphs", "clusters"]:
            if dataset_name in results[embedding_type]:
                print(f"\n  {dataset_name.upper()}:")
                result_df = results[embedding_type][dataset_name]
                for rank in range(len(result_df)):
                    display_result(result_df, dataset_name, embedding_type, rank)


def save_results_to_file(all_results, output_file):
    """Save results to a text file for later review."""
    with open(output_file, "w", encoding="utf-8") as f:
        for results in all_results:
            f.write("\n" + "=" * 80 + "\n")
            f.write(f"QUESTION: {results['question']}\n")
            f.write("=" * 80 + "\n")

            for embedding_type in ["free", "openai"]:
                f.write(f"\n{'─'*80}\n")
                f.write(f"{embedding_type.upper()} EMBEDDINGS\n")
                f.write(f"{'─'*80}\n")

                for dataset_name in ["talks", "paragraphs", "clusters"]:
                    if dataset_name in results[embedding_type]:
                        f.write(f"\n  {dataset_name.upper()}:\n")
                        result_df = results[embedding_type][dataset_name]

                        for rank in range(len(result_df)):
                            row = result_df.iloc[rank]
                            f.write(f"    [{rank + 1}] {row['title']}\n")
                            f.write(f"        Speaker: {row['speaker']}\n")
                            f.write(
                                f"        Conference: {row['season']} {row['year']}\n"
                            )
                            f.write(
                                f"        Similarity Score: {row['similarity_score']:.4f}\n"
                            )
                            f.write(f"        URL: {row['url']}\n")
                            f.write("\n")


if __name__ == "__main__":
    # Define questions to search
    questions = [
        "This text is completely irrelevant, and isn't even a question.",
        "What are the key insights from the most recent conference talks?",
    ]

    # Get data directory path
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

    # Search each question
    all_results = []
    for question in questions:
        results = search_question(question, data_dir)
        all_results.append(results)
        display_results(results)

    # Save results to file
    output_file = os.path.join(data_dir, "similarity_search_results.txt")
    save_results_to_file(all_results, output_file)
    print(f"\n{'='*80}")
    print(f"Results saved to: {output_file}")
    print(f"{'='*80}\n")
