import pandas as pd
from sentence_transformers import SentenceTransformer
import torch
from datetime import datetime
import os
import shutil


def generate_embeddings(csv_file, column_name, output_dir="output_embeddings"):
    """Generates and adds sentence embeddings to a CSV file with optimized performance."""
    try:
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        # Load the CSV file into a pandas DataFrame
        df = pd.read_csv(csv_file)

        # Initialize the sentence transformer model
        model = SentenceTransformer("all-MiniLM-L6-v2")

        # Move model to GPU if available
        if torch.cuda.is_available():
            model = model.to("cuda")
            print("Using GPU for encoding")
        else:
            print("Using CPU for encoding")

        texts = df["text"].tolist()
        embeddings = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).tolist()

        df["embedding"] = embeddings
        output_file = os.path.join(output_dir, f"free_{column_name}s.csv")
        df.to_csv(output_file, index=False)
        print(f"Embeddings generated and saved to '{output_file}'")

    except Exception as e:
        print(f"An error occurred: {e}")


if __name__ == "__main__":
    # Get the data directory path
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    output_dir = os.path.join(data_dir, "free")

    # Input file paths
    talks_file = os.path.join(data_dir, "SCRAPED_TALKS.csv")
    paragraphs_file = os.path.join(data_dir, "SCRAPED_PARAGRAPHS.csv")

    print("Start talks:", datetime.now().strftime("%H:%M:%S"))
    generate_embeddings(talks_file, "talk", output_dir)
    print("Start paragraphs:", datetime.now().strftime("%H:%M:%S"))
    generate_embeddings(paragraphs_file, "paragraph", output_dir)
    print("Finish:", datetime.now().strftime("%H:%M:%S"))
