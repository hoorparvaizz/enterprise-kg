# Enterprise Knowledge Guard – Policy-Aware RAG Assistant

Enterprise Knowledge Guard is a lightweight **Retrieval-Augmented Generation (RAG)** system that answers IT/policy-style questions using **PyTorch-based Transformer encoders**, **FAISS** for vector search, and an **LLM** for grounded responses. It also includes a simple **evaluation suite** and **TensorFlow-based confidence scoring** over retrieved documents.

> Goal: Demonstrate how to build a small but realistic enterprise RAG pipeline with proper retrieval, scoring, and evaluation – not just a toy chatbot.

---

## ✨ Features

- 🔍 **Document Ingestion & Chunking**  
  - Loads `.txt` files from a `docs/` directory  
  - Splits long documents into manageable chunks with metadata (title, category, section)

- 🧠 **PyTorch-Based Embeddings**  
  - Uses `transformers` + `AutoTokenizer` + `AutoModel`  
  - Implements custom mean pooling over the last hidden state  
  - Runs on **MPS (Apple Silicon)**, CUDA, or CPU depending on availability

- 📚 **Vector Search with FAISS**  
  - Stores embeddings in a FAISS index  
  - Performs similarity search over document chunks  
  - Applies a similarity threshold to filter weak matches

- ✅ **TensorFlow Confidence Rescoring**  
  - Converts raw similarity scores into a softmax-based confidence distribution  
  - Attaches `tf_confidence` to each retrieved chunk  
  - Acts as a lightweight TensorFlow component in the pipeline

- 💬 **LLM-Powered Answer Generation**  
  - Uses a text-to-text LLM (e.g., `google/flan-t5-base`) via Hugging Face `pipeline`  
  - Answers questions **strictly based on retrieved context**  
  - Falls back to an “I don’t know” style answer when context is insufficient

- 📊 **Evaluation Suite**  
  - Runs a curated set of policy-style queries  
  - Checks answers via simple keyword matching  
  - Reports:
    - Total questions  
    - Answered vs fallback  
    - Keyword-level accuracy  

---

## 🏗️ Architecture (High Level)

```text
Text Docs (.txt in docs/)
        │
        ▼
[Ingestion + Chunking]
        │
        ▼
[PyTorch Embeddings (Transformer Encoder)]
        │
        ▼
[FAISS Index]
        │
        ▼
Question ──▶ [PyTorch Embeddings] ─▶ [FAISS Search] ─▶ [TF Confidence Rescoring]
                                                    │
                                                    ▼
                                            [Top-k Context Chunks]
                                                    │
                                                    ▼
                                            [LLM (Flan-T5)]
                                                    │
                                                    ▼
                                          Grounded Final Answer
