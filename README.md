# Vietnamese QA System: Two-Stage RAG Pipeline 🇻🇳

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-F9DC3E.svg)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-green.svg)

An applied AI portfolio project demonstrating a robust, production-grade Retrieval-Augmented Generation (RAG) pipeline for Vietnamese Machine Reading Comprehension, built and evaluated on the **UIT-ViQuAD2.0** dataset.

## 📌 Project Overview
This project tackles the unique challenges of Vietnamese NLP in information retrieval. It filters thousands of Wikipedia documents to find the exact context containing the answer to a user's natural language query, and then extracts the precise short answer.

The final architecture utilizes a **Two-Stage "Retrieve & Re-rank" funnel**, optimizing for both computational speed and high-precision semantic matching.

## 🏗️ Architecture

### 1. Stage 1: High-Recall Dense Retrieval (Bi-Encoder)
* **Model**: `intfloat/multilingual-e5-base`
* **Database**: FAISS (`IndexFlatIP`)
* **Process**: Queries and deduplicated contexts are encoded into dense vectors. FAISS performs a maximum inner product search to instantly retrieve the top 30 semantic candidates out of the knowledge base.

### 2. Stage 2: High-Precision Reranking (Cross-Encoder)
* **Model**: `BAAI/bge-reranker-v2-m3`
* **Process**: The top 30 candidates are passed to a state-of-the-art multilingual Cross-Encoder. The model processes the query and context pairs simultaneously, utilizing deep word-by-word attention to re-rank the candidates and output the absolute best Top-3 contexts.

### 3. Stage 3: Exact Answer Extraction (MRC Reader)
* **Model**: `nguyenvulebinh/vi-mrc-base`
* **Process**: An Extractive QA pipeline reads the highest-ranked context and extracts the precise substring that answers the user's query.

## 📊 Performance Metrics (Validation Set)

| Metric | Score | Description |
| :--- | :--- | :--- |
| **Recall@1** | `64.03%` | The true context is perfectly ranked at position #1. |
| **Recall@3** | `68.50%` | The true context is found within the top 3 candidates. |

## 🧠 Engineering Journey & Data-Driven Decisions

Building an effective RAG system for Vietnamese required navigating specific linguistic and structural challenges. Here is a summary of the iterative experiments that shaped the final architecture:

### 1. The Vietnamese Tokenization Challenge (Why Hybrid Search Failed)
* **Hypothesis:** Combining Dense Search (E5) with Sparse Search (BM25) via Reciprocal Rank Fusion (RRF) would improve overall recall.
* **Finding:** Recall@3 degraded. Root-cause analysis revealed that standard space-delimited tokenization breaks Vietnamese text into syllables (e.g., "Hà Nội" -> "Hà", "Nội"), causing massive false-positive keyword matches in BM25.
* **Iteration:** Implemented the `pyvi` segmenter to group syllables into true dictionary words. While this cleaned the sparse index, the RRF formula mathematically dragged down the superior E5 dense model (the "RRF Mediocrity Trap").
* **Conclusion:** Scrapped BM25 entirely in favor of a pure dense pipeline upgraded with a Cross-Encoder.

### 2. The Pronoun Disconnect (Why Context Chunking Failed)
* **Hypothesis:** Chunking long Wikipedia paragraphs into 150-word sliding windows would prevent embedding truncation and improve E5's semantic density.
* **Finding:** Recall dropped. Chunking artificially severed semantic cohesion (e.g., separating "Phạm Văn Đồng" in Chunk 1 from "He was born in..." in Chunk 2), causing the model to fail on entity-specific queries.
* **Conclusion:** Maintained full-length contexts, relying on E5's 512-token capacity, which proved optimal for the ViQuAD dataset structure.

### 3. Evaluation Integrity
* Resolved a major evaluation flaw by aligning the evaluation corpus (testing validation queries against a FAISS index built strictly from validation contexts), which spiked baseline Recall@3 from ~4% to 69%.

## 🚀 Quick Start

```python
# Install dependencies
pip install -U datasets sentence-transformers transformers torch faiss-cpu pyvi

# Run the pipeline evaluation (requires GPU for Stage 2 & 3)
python vietnamese_miniRAG.py
