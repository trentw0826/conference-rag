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

- **`scraper.py`** - Scrapes LDS General Conference talks from the official website
- **`free_embeddings.py`** - Generates embeddings using the free SentenceTransformer model
- **`openai_embeddings.py`** - Generates embeddings using OpenAI's embedding API
- **`clusters.py`** - Performs k-means clustering on embeddings to identify similar content
- **`config.json`** - Configuration file for API keys and scraping parameters

## Getting Started

### Prerequisites

```bash
pip install requests beautifulsoup4 pandas sentence-transformers torch openai tiktoken scikit-learn numpy
```

### Configuration

1. Edit `config.json` to add your OpenAI API key (if using OpenAI embeddings):
```json
{
  "openaiKey": "your-api-key-here",
  "years": 7
}
```

2. The `years` parameter controls how many years of conference talks to scrape.

### Usage

1. **Scrape Conference Talks:**
   ```bash
   python scraper.py
   ```

2. **Generate Free Embeddings:**
   ```bash
   python free_embeddings.py
   ```

3. **Generate OpenAI Embeddings:**
   ```bash
   python openai_embeddings.py
   ```

4. **Cluster Embeddings:**
   ```bash
   python clusters.py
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
