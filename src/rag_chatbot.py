"""
RAG Chatbot - Retrieval-Augmented Generation

This script implements a simple RAG workflow:
1. User asks a question
2. Retrieve relevant content using embeddings
3. Augment the prompt with retrieved context
4. Send augmented prompt to ChatGPT
5. Display the response
"""

import pandas as pd
import numpy as np
import ast
import os
import json
import sys
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity

# Load configuration
config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.json")
with open(config_path) as config:
    config_data = json.load(config)
    openaiKey = config_data["openaiKey"]

# Initialize OpenAI client
client = OpenAI(api_key=openaiKey)

# Minimum similarity threshold below which we consider results not relevant
MIN_SIMILARITY = 0.6

# Global models and data cache
free_model = None
loaded_data = {}


def load_embeddings_file(file_path):
    """Load a CSV file with embeddings and convert string embeddings to numpy arrays."""
    if file_path in loaded_data:
        return loaded_data[file_path]

    df = pd.read_csv(file_path)

    # Parse embeddings more efficiently
    embeddings = []
    for idx, emb_str in enumerate(df["embedding"]):
        try:
            embeddings.append(np.array(ast.literal_eval(emb_str)))
        except Exception as e:
            embeddings.append(None)

    df["embedding"] = embeddings
    df = df[df["embedding"].notna()]
    loaded_data[file_path] = df
    return df


def generate_free_embedding(text):
    """Generate embedding using free SentenceTransformer model."""
    global free_model
    if free_model is None:
        print("Loading SentenceTransformer model (this may take a moment)...")
        free_model = SentenceTransformer("all-MiniLM-L6-v2")
    embedding = free_model.encode([text], normalize_embeddings=True)[0]
    return embedding


def generate_openai_embedding(text):
    """Generate embedding using OpenAI API."""
    text = text.replace("\n", " ")
    response = client.embeddings.create(input=[text], model="text-embedding-3-small")
    return np.array(response.data[0].embedding)


def clarify_question(question, model="gpt-3.5-turbo"):
    """
    Ask OpenAI to rephrase/clarify the user's question for the purpose of embedding/search.

    Returns a short, focused rewrite suitable for semantic search. If clarification
    fails, returns the original question.
    """
    try:
        system_msg = (
            "You are an assistant that rewrites user questions to be concise, explicit, "
            "and optimized for semantic search over LDS General Conference talk content. "
            "Keep the meaning and intent exactly the same, expand short phrases into "
            "clear search-friendly queries, and return ONLY the clarified query on a "
            "single line with no commentary."
        )

        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": f"Original question: {question}"},
            ],
            temperature=0.0,
            max_tokens=128,
        )

        clarified = response.choices[0].message.content.strip()
        # Keep only the first line in case model returns extra lines
        clarified_line = clarified.splitlines()[0].strip()
        if clarified_line:
            return clarified_line
        return question
    except Exception:
        # On any failure, fall back to original question
        return question


def find_top_similar(query_embedding, df, top_k=3):
    """Find the top K most similar items to the query embedding."""
    embeddings_matrix = np.vstack(df["embedding"].values)
    # Reshape query embedding to 2D array for cosine_similarity
    query_2d = query_embedding.reshape(1, -1)
    similarities = cosine_similarity(query_2d, embeddings_matrix)[0]
    top_indices = np.argsort(similarities)[-top_k:][::-1]

    result_df = df.iloc[top_indices].copy()
    result_df["similarity_score"] = similarities[top_indices]
    return result_df


def retrieve_context(question, embedding_type="free", dataset="paragraphs", top_k=3):
    """
    Retrieve relevant context for a question.

    Args:
        question: The question string
        embedding_type: "free" or "openai"
        dataset: "talks", "paragraphs", or "clusters"
        top_k: Number of results to return

    Returns:
        List of tuples: (content, metadata, similarity_score)
    """
    # Get data directory
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

    # Map dataset to file path
    file_mapping = {
        "talks": {
            "free": os.path.join(data_dir, "free", "free_talks.csv"),
            "openai": os.path.join(data_dir, "openai", "openai_talks.csv"),
        },
        "paragraphs": {
            "free": os.path.join(data_dir, "free", "free_paragraphs.csv"),
            "openai": os.path.join(data_dir, "openai", "openai_paragraphs.csv"),
        },
        "clusters": {
            "free": os.path.join(data_dir, "free_3_clusters.csv"),
            "openai": os.path.join(data_dir, "openai_3_clusters.csv"),
        },
    }

    file_path = file_mapping[dataset][embedding_type]

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found: {file_path}")

    # Load embeddings
    df = load_embeddings_file(file_path)

    # Clarify the question for embedding/search
    print("Clarifying question for better search embeddings...")
    clarified_question = clarify_question(question)
    if clarified_question != question:
        print(f"Clarified question: {clarified_question}")

    # Generate embedding for (clarified) question
    print(f"Generating {embedding_type} embedding for question...")
    if embedding_type == "free":
        query_embedding = generate_free_embedding(clarified_question)
    else:
        query_embedding = generate_openai_embedding(clarified_question)

    # Find similar content
    print(f"Searching {dataset} for relevant content...")
    results_df = find_top_similar(query_embedding, df, top_k=top_k)

    # Format results
    retrieved_items = []
    for idx, row in results_df.iterrows():
        item = {
            "text": row["text"],
            "title": row["title"],
            "speaker": row["speaker"],
            "conference": f"{row['season']} {row['year']}",
            "similarity": row["similarity_score"],
            "url": row.get("url", ""),
        }
        retrieved_items.append(item)

    return retrieved_items


def build_augmented_prompt(question, context_items, dataset="paragraphs"):
    """
    Build an augmented prompt with retrieved context.

    Args:
        question: The original question
        context_items: List of retrieved items
        dataset: Type of dataset used

    Returns:
        Augmented prompt string
    """
    prompt = f"""You are a helpful assistant knowledgeable about LDS General Conference talks.

I have retrieved the following relevant conference talk content to help answer your question:

"""

    for i, item in enumerate(context_items, 1):
        prompt += f"\n--- Source {i} ---\n"
        prompt += f"Title: {item['title']}\n"
        prompt += f"Speaker: {item['speaker']}\n"
        prompt += f"Date: {item['conference']}\n"
        prompt += f"Relevance Score: {item['similarity']:.2%}\n"

        # Format text appropriately based on dataset type
        if isinstance(item["text"], list):
            # Clusters contain lists of text segments
            prompt += "Content excerpts:\n"
            for excerpt in item["text"][:2]:  # Include top 2 excerpts
                prompt += f"  - {excerpt[:200]}...\n"
        else:
            # Paragraphs and talks are strings
            max_chars = 400
            text = item["text"]
            if len(text) > max_chars:
                text = text[:max_chars] + "..."
            prompt += f"Content: {text}\n"

        if item["url"]:
            prompt += f"Source URL: {item['url']}\n"

    prompt += f"\n\nUser's Question: {question}\n\n"
    prompt += "Based on the conference talk content provided above, please answer the user's question. "
    prompt += "If the sources don't contain relevant information, indicate that. "
    prompt += "Feel free to provide additional context from your general knowledge of gospel principles."

    return prompt


def query_chatgpt(augmented_prompt, model="gpt-3.5-turbo"):
    """
    Send the augmented prompt to ChatGPT and get a response.

    Args:
        augmented_prompt: The prompt with context
        model: OpenAI model to use

    Returns:
        Response text from ChatGPT
    """
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant knowledgeable about LDS General Conference talks.",
            },
            {"role": "user", "content": augmented_prompt},
        ],
        temperature=0.7,
        max_tokens=1000,
    )
    return response.choices[0].message.content


def display_sources(context_items):
    """Display the retrieved source information."""
    print("\n" + "=" * 80)
    print("RETRIEVED SOURCES")
    print("=" * 80)
    for i, item in enumerate(context_items, 1):
        print(f"\n[{i}] {item['title']}")
        print(f"    Speaker: {item['speaker']}")
        print(f"    Date: {item['conference']}")
        print(f"    Relevance: {item['similarity']:.1%}")


def chat_loop():
    """Interactive chat loop for RAG chatbot."""
    print("\n" + "=" * 80)
    print("CONFERENCE RAG CHATBOT")
    print("=" * 80)
    print("\nAsk questions about LDS General Conference talks!")
    print("The system will retrieve relevant content and augment your question.")
    print("\nCommands:")
    print("  'quit' or 'exit' - Exit the program")
    print("  'settings' - Change retrieval settings")
    print("=" * 80 + "\n")

    # Default settings
    embedding_type = "free"  # or "openai"
    dataset = "paragraphs"  # or "talks", "clusters"
    show_sources = True

    while True:
        try:
            # Get user question
            question = input("You: ").strip()

            if not question:
                continue

            if question.lower() in ["quit", "exit"]:
                print("Goodbye!")
                break

            if question.lower() == "settings":
                print("\nCurrent Settings:")
                print(f"  Embedding Type: {embedding_type}")
                print(f"  Dataset: {dataset}")
                print(f"  Show Sources: {show_sources}")
                print(
                    "\nTo change settings, modify the code or submit a feature request."
                )
                continue

            # Retrieve context
            print("\nRetrieving relevant content...")
            try:
                context_items = retrieve_context(
                    question, embedding_type=embedding_type, dataset=dataset, top_k=3
                )
            except FileNotFoundError as e:
                print(f"Error: {e}")
                print(
                    "Make sure you've run the embedding and clustering scripts first."
                )
                continue

            # Display sources if requested
            if show_sources:
                display_sources(context_items)

            # If top similarity is below threshold, give a custom response
            try:
                top_score = (
                    max([it["similarity"] for it in context_items])
                    if context_items
                    else 0.0
                )
            except Exception:
                top_score = 0.0

            if top_score < MIN_SIMILARITY:
                print("\n" + "-" * 80)
                print(
                    "Assistant: I couldn't find conference talks that are relevant enough to your question. "
                    "Please try rephrasing, or ask a question specifically about General Conference talks."
                )
                print("-" * 80 + "\n")
                continue

            # Build augmented prompt
            print("\nBuilding augmented prompt...")
            augmented_prompt = build_augmented_prompt(question, context_items, dataset)

            # Query ChatGPT
            print("\nQuerying ChatGPT...")
            response = query_chatgpt(augmented_prompt)

            # Display response
            print("\n" + "-" * 80)
            if response:
                print("Assistant: " + response)
            else:
                print("Assistant: No response received.")
            print("-" * 80 + "\n")

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")
            print("Please try again or check your configuration.\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Command-line mode: answer a single question
        question = " ".join(sys.argv[1:])
        print(f"\nQuestion: {question}\n")

        try:
            context_items = retrieve_context(
                question, embedding_type="openai", dataset="paragraphs", top_k=3
            )
            display_sources(context_items)

            # If top similarity is below threshold, give a custom response
            try:
                top_score = (
                    max([it["similarity"] for it in context_items])
                    if context_items
                    else 0.0
                )
            except Exception:
                top_score = 0.0

            if top_score < MIN_SIMILARITY:
                print("\n" + "-" * 80)
                print(
                    "Assistant: I couldn't find conference talks that are relevant enough to your question."
                )
                print("-" * 80 + "\n")
            else:
                augmented_prompt = build_augmented_prompt(question, context_items)
                print("\nGenerating response...")
                response = query_chatgpt(augmented_prompt)

                print("\n" + "=" * 80)
                print("RESPONSE")
                print("=" * 80)
                print(response)
                print("=" * 80 + "\n")

        except Exception as e:
            print(f"Error: {e}")
    else:
        # Interactive mode
        chat_loop()
