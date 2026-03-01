# Conference RAG

## Overview

This is an educational project designed to test the effectiveness of **Retrieval-Augmented Generation (RAG)** in producing helpful LLM responses about specific data. The project uses LDS church conference talks as a case study to evaluate how well RAG systems can retrieve and generate relevant information from a focused corpus of text.

A key component of this project is comparing the performance and effectiveness of different embedding approaches:

- **Free embeddings** using open-source models (SentenceTransformer with 'all-MiniLM-L6-v2')
- **OpenAI embeddings** using commercial embedding APIs (text-embedding-3-small)

## Project Purpose

The primary goals of this project are to:

1. Understand how RAG systems work in practice
2. Evaluate the quality of embeddings in retrieving relevant information
3. Compare cost vs. performance tradeoffs between free and commercial embedding models
4. Explore clustering techniques to organize and retrieve similar content
5. Build a foundation for understanding semantic search and information retrieval

## Project Structure

```
conference-rag/
├── src/                    # Source code
│   ├── __init__.py
│   ├── scraper.py         # Scrapes LDS General Conference talks
│   ├── free_embeddings.py # Generates embeddings using SentenceTransformer
│   ├── openai_embeddings.py # Generates embeddings using OpenAI API
│   ├── clusters.py        # K-means clustering on embeddings
│   ├── similarity_search.py # Semantic search for relevant talks
│   └── rag_chatbot.py     # Interactive RAG chatbot with ChatGPT
├── data/                   # Output directory (generated)
├── config.json            # Configuration file (not in git)
├── config.example.json    # Configuration template
├── requirements.txt       # Python dependencies
├── setup.py              # Package setup file
├── .gitignore            # Git ignore patterns
├── README.md             # This file
├── SIMILARITY_ANALYSIS.md # Analysis of similarity search results
└── IMPLEMENTATION_NOTES.md # RAG implementation notes
```

### Key Files

- **`src/scraper.py`** - Scrapes LDS General Conference talks from the official website
- **`src/free_embeddings.py`** - Generates embeddings using the free SentenceTransformer model
- **`src/openai_embeddings.py`** - Generates embeddings using OpenAI's embedding API
- **`src/clusters.py`** - Performs k-means clustering on embeddings to identify similar content
- **`src/similarity_search.py`** - Performs semantic similarity search to find relevant talks for questions
- **`src/rag_chatbot.py`** - Interactive RAG chatbot that augments prompts with retrieved context and queries ChatGPT
- **`config.json`** - Configuration file for API keys and scraping parameters (excluded from git)

## Getting Started

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- OpenAI API key for ChatGPT features
- (Optional) CUDA-capable GPU for faster embedding generation

### Installation

1. **Clone the repository:**

   ```bash
   git clone <repository-url>
   cd conference-rag
   ```

2. **Create a virtual environment (recommended):**

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

   Or install the package in development mode:

   ```bash
   pip install -e .
   ```

### Configuration

1. **Create your configuration file:**

   ```bash
   cp config.example.json config.json
   ```

2. **Edit `config.json`** to add your OpenAI API key (if using OpenAI embeddings):

   ```json
   {
     "openaiKey": "your-api-key-here",
     "years": 7
   }
   ```

   - `openaiKey`: Your OpenAI API key (only needed for OpenAI embeddings)
   - `years`: Number of years of conference talks to scrape

### Usage

1. **Scrape Conference Talks:**

   ```bash
   python -m src.scraper
   ```

   or

   ```bash
   python src/scraper.py
   ```

2. **Generate Free Embeddings:**

   ```bash
   python -m src.free_embeddings
   ```

   or

   ```bash
   python src/free_embeddings.py
   ```

3. **Generate OpenAI Embeddings:**

   ```bash
   python -m src.openai_embeddings
   ```

   or

   ```bash
   python src/openai_embeddings.py
   ```

4. **Cluster Embeddings:**

   ```bash
   python -m src.clusters
   ```

   or

   ```bash
   python src/clusters.py
   ```

5. **Search for Similar Content:**

   ```bash
   python -m src.similarity_search
   ```

   or

   ```bash
   python src/similarity_search.py
   ```

   This script will search for the most relevant talks, paragraphs, and clusters for predefined questions using both embedding methods. Results are saved to `data/similarity_search_results.txt`. See [SIMILARITY_ANALYSIS.md](SIMILARITY_ANALYSIS.md) for a detailed analysis of the results.

6. **Interactive RAG Chatbot:**

   ```bash
   python -m src.rag_chatbot
   ```

   or

   ```bash
   python src/rag_chatbot.py
   ```

   Launch an interactive chatbot that uses retrieval-augmented generation. Ask questions and the system will:
   - Retrieve relevant conference talk content using embeddings
   - Augment your question with the retrieved context
   - Send the augmented prompt to ChatGPT
   - Display an informed response with source citations

   **Command-line mode** (answer a single question without interaction):

   ```bash
   python src/rag_chatbot.py "How can I strengthen my faith?"
   ```

## Embedding Comparison

### Free Embeddings (SentenceTransformer)

- **Model:** all-MiniLM-L6-v2
- **Pros:** No cost, runs locally, GPU-accelerated
- **Cons:** Lower dimensional space, potentially less semantic understanding

### OpenAI Embeddings

- **Model:** text-embedding-3-small
- **Pros:** High-quality embeddings, strong semantic understanding
- **Cons:** API costs, requires internet connection

## Educational Outcomes

Through this project, you will learn about:

- Web scraping and data collection
- Text preprocessing and chunking
- Vector embeddings and semantic similarity
- Clustering algorithms (k-means)
- RAG system architecture
- Tradeoffs between different embedding approaches

## Future Enhancements

Potential extensions to this project:

- Implement a query interface for retrieving relevant talks
- Add evaluation metrics for retrieval quality
- Test additional embedding models
- Implement hybrid search (keyword + semantic)
- Build a simple chat interface using retrieved context

## License

This is an educational project for learning purposes.
