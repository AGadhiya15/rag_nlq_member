**In order to run this application, You need to provide YOUR_OPENAI_API_KEY**

**Design Notes In your README.md, describe several alternative approaches you considered for building the question-answering system.**

1) Keyword / Rule-Based Search (BM25 + regex)
How it works: Tokenize questions, run BM25/TF-IDF over message text, optionally apply regexes for dates/counts.
Pros: Simple, very cheap, predictable; no external APIs required.
Cons: Brittle phrasing, weak semantic understanding; hard to combine multiple facts; requires hand-rolled extractors.
When it wins: Narrow question templates (“how many…”, “when is…”) with well-formatted text.

2) Hybrid Retrieval (BM25 + Vectors + Re-ranking)
How it works: Combine lexical (BM25) and semantic (embeddings) retrievals.
Pros: Best of both worlds; strong recall and precision.
Cons: Extra infra/latency; more moving parts.
When it wins: Larger/longer corpora or noisy text where either lexical or vectors alone underperform.

3) Lightweight Structured Extraction → Query
How it works: Pre-parse messages into a small schema (member, entities, locations, dates, counts), then query that structure.
Pros: Very fast at runtime; deterministic answers once extracted.
Cons: Up-front NLP/regex work; misses facts that don’t match patterns; error-prone if data is noisy.
When it wins: Highly repetitive formats and stable phrasing in messages.


**Data Insights: Analyze the dataset and identify anomalies or inconsistencies in the member data. Summarize your findings briefly in your README.md.**


1) Similar or Duplicate Member Names:
Some messages (such as "Lily O'Sullivan" vs. "Lily O'Sullivan") have the same user_name but significantly different punctuation or space.

2) Unequal Distribution of Messages:
Some members have significantly more messages than others, such as Layla Kawaguchi and Sophia Al-Farsi.Some members only have one or two messages, which could cause less active members' semantic recall to be skewed.

3) Some Prompts Have No Direct Responses:
Structured features such as "number of cars" and "favorite restaurants" are absent from the dataset.As a result, it is reasonable for some example questions, like "How many cars does Vikram Desai have?" to respond "I don't know."

4) Missing Timezones and Inconsistent Date Formats
Timezone offsets are included in the majority of timestamps (e.g., 2025-06-21T23:14:55.160482+00:00), however some entries lack offsets or have slightly different formats.

The dataset offers rich contextual text that facilitates retrieval-based question answering (RAG) in spite of these discrepancies.
To enhance retrieval quality, data normalization (uniform name casing, text cleaning, and timestamp parsing) was applied during the ingestion stage.