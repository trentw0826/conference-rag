# Semantic Search Granularity Analysis: Talks vs. Paragraphs vs. Clusters

## Overview

Analysis of how semantic search results differ when searching at three different levels of text granularity: full talks, individual paragraphs, and pre-computed 3-cluster summaries. The data reveals important distinctions in retrieval quality, relevance scores, and content selection.

## Key Findings

### 1. Similarity Score Progression by Granularity

A clear pattern emerges across both relevant and irrelevant queries: **similarity scores increase as text becomes more granular**. When searching for "How can I gain a testimony of Jesus Christ?", the free embeddings results show:

- **Full talks**: 0.5621-0.5759 (lowest scores)
- **Paragraphs**: 0.7227-0.7394 (highest scores)
- **Clusters**: 0.7065-0.7473 (highest scores, slightly lower than paragraphs)

This progression occurs because full talks contain substantial contextual material that may not directly address the query, reducing overall similarity scores. Individual paragraphs maintain tighter semantic alignment with the question, yielding higher similarity metrics. The cluster approach (3 key excerpts per talk) performs comparably to paragraphs, suggesting that strategic content selection can recover much of the precision lost in full-text searches.

### 2. Content Selection Differences: Relevant Queries

For topically aligned questions like "What are some ways to deal with challenges in life and find a purpose?", the three approaches sometimes select **completely different source materials**:

**Free embeddings results:**

- **Talks** prioritized: "Focus on Jesus Christ" (0.5324), "Hallmarks of Happiness" (0.4448)
- **Paragraphs** prioritized: "Be of Good Cheer" (0.5962), "A Higher Joy" (0.5939)
- **Clusters** prioritized: "Opposition in All Things" (0.5607), "Focus on Jesus Christ" (0.5402)

Notice that "Focus on Jesus Christ" appears in both talks and clusters (indicating its relevance is robust), but it ranks first in talks and second in clusters. Meanwhile, "Be of Good Cheer" only appears in the paragraph results—suggesting that full talks contain too much noise for this particular talk to rank highly, but the specific paragraph containing the most relevant content achieves top ranking. This indicates that **paragraph-level search excels at surfacing the exact relevant sections within otherwise lower-ranking talks**.

### 3. Out-of-Domain Query Behavior

The out-of-domain query "How can I fix my car if it won't start?" reveals critical differences in how granularity affects irrelevant searches:

**Free embeddings similarity scores:**

- **Talks**: 0.1538-0.2181 (very low, correctly indicating no relevance)
- **Paragraphs**: 0.3414-0.3547 (slightly higher)
- **Clusters**: 0.2103-0.2488 (intermediate)

The paragraph-level search achieves higher similarity scores on an irrelevant query, which could be problematic. However, examining which paragraphs were selected—"Your Great Adventure," "Sisters Participation in the Gathering of Israel," and "He Is Risen with Healing in His Wings"—reveals they contain words like "adventure," "gathering," and "healing" that appear in various contexts. The talk-level search, benefiting from broader context, better suppresses these false positives, yielding appropriately low scores that correctly signal irrelevance. **This suggests paragraph search may require additional filtering mechanisms to avoid false positives, while talk-level search has built-in noise reduction through contextual averaging**.

### 4. Consistency Across Embedding Methods

The same granularity patterns hold across both embedding methods tested (free SentenceTransformer and OpenAI). For the testimony question:

**OpenAI embeddings:**

- **Talks**: 0.6154-0.6501
- **Paragraphs**: 0.7036-0.7203
- **Clusters**: 0.7050-0.7309

While OpenAI scores are slightly different than free embeddings, the relative ranking by granularity remains consistent, and the same talks frequently appear across methods. This consistency suggests the findings are **fundamental to text granularity rather than embedding model artifacts**.

## Implications and Recommendations

### Optimal Use Cases by Granularity

**Full Talks (Lowest Scores, Broadest Context)**

- Best for: Discovering related material beyond direct keyword matches
- Best for: Situations where context-rich responses are more important than precision
- Limitation: Lower relevance scores may require threshold adjustment
- Use when: User wants comprehensive understanding from full sources

**Paragraphs (Highest Scores, Maximum Precision)**

- Best for: Finding exact answers to specific questions
- Best for: Building augmented prompts where precise context matters
- Limitation: May return overly specific fragments lacking broader context
- Recommendation: Preferred default for RAG systems seeking maximum relevance
- Use when: User needs targeted information for answering specific questions

**Clusters (Balanced Approach)**

- Best for: Balancing precision with broader context (3 key excerpts per talk)
- Best for: Computational efficiency (pre-selected content reduces processing)
- Best for: Reducing false positives on out-of-domain queries
- Advantage: Faster processing than paragraph-by-paragraph search
- Use when: Performance is important without sacrificing too much precision

### Design Implications for RAG Systems

1. **RAG Augmentation Strategy**: For the RAG chatbot implementation, paragraph-level search provides the highest precision for context augmentation, enabling more focused and relevant prompt augmentation.

2. **Threshold Calibration**: Systems using paragraph search may need higher similarity thresholds to filter false positives on out-of-domain queries (suggested: adjust thresholds 0.05-0.10 higher than talk-based systems).

3. **Hybrid Approach Opportunity**: A hybrid system could use paragraph retrieval for initial candidate selection (high precision), then validate against full talk context (low false positive rate) for maximum effectiveness.

4. **Default Recommendation**: For the current RAG chatbot, paragraph-level search represents the optimal choice, offering the best balance of relevance precision, computational efficiency, and practical utility for augmenting LLM prompts.
