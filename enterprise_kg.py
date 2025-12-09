import os
import json
import argparse
from typing import List, Dict, Tuple

import numpy as np
import faiss

import torch
import tensorflow as tf
from transformers import AutoTokenizer, AutoModel, AutoModelForSeq2SeqLM, pipeline

# -----------------------------
# CONFIG
# -----------------------------

DOCS_DIR = "docs"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GEN_MODEL_NAME = "google/flan-t5-base"  # small-ish, works on CPU
INDEX_PATH = "faiss_index.bin"
META_PATH = "index_metadata.json"

TOP_K = 4
SIMILARITY_THRESHOLD = 0.1  # tune if needed


# -----------------------------
# UTILITIES
# -----------------------------

def load_documents(docs_dir: str) -> List[Dict]:
    docs = []
    for fname in os.listdir(docs_dir):
        if not fname.lower().endswith(".txt"):
            continue
        path = os.path.join(docs_dir, fname)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        docs.append(
            {
                "title": fname,
                "path": path,
                "category": infer_category_from_name(fname),
                "text": text,
            }
        )
    return docs


def infer_category_from_name(fname: str) -> str:
    name = fname.lower()
    if "security" in name:
        return "security"
    if "policy" in name:
        return "policy"
    if "it" in name:
        return "it"
    return "general"


def chunk_text(text: str, max_chars: int = 200) -> List[str]:
    # simple chunking by sentences / periods; not perfect, but fine
    sentences = text.replace("\n", " ").split(".")
    chunks = []
    current = ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(current) + len(sent) + 1 <= max_chars:
            current += (" " if current else "") + sent + "."
        else:
            chunks.append(current.strip())
            current = sent + "."
    if current:
        chunks.append(current.strip())
    return chunks


def normalize_embeddings(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-10
    return x / norms


# -----------------------------
# INDEXING
# -----------------------------


# -----------------------------
# PYTORCH EMBEDDING HELPER
# -----------------------------

device = "mps" if torch.backends.mps.is_available() else (
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Use the config one or redefine. The snippet redefined it, but we have it at line 17.
# We will use the existing constant but load the model here.
print("Loading PyTorch embedding model...")
embed_tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_NAME)
embed_model = AutoModel.from_pretrained(EMBEDDING_MODEL_NAME).to(device)
embed_model.eval()


@torch.no_grad()
def get_embeddings(texts: List[str]) -> torch.Tensor:
    """
    Computes mean pooled embeddings for a list of texts using a PyTorch Transformer encoder.
    """
    encoded = embed_tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    ).to(device)

    outputs = embed_model(**encoded)
    # outputs.last_hidden_state: [batch, seq, hidden]
    last_hidden = outputs.last_hidden_state  # (B, T, H)
    mask = encoded["attention_mask"].unsqueeze(-1)  # (B, T, 1)
    masked_hidden = last_hidden * mask

    # Mean pooling over valid tokens
    sum_hidden = masked_hidden.sum(dim=1)
    lengths = mask.sum(dim=1).clamp(min=1)  # avoid division by zero
    mean_pooled = sum_hidden / lengths

    return mean_pooled.cpu()  # (B, H)


# -----------------------------
# TENSORFLOW SCORING HELPER
# -----------------------------

def tf_rescore_similarities(sim_scores: List[float]) -> List[float]:
    """
    Uses TensorFlow to compute a softmax-based confidence distribution over similarity scores.
    This is a lightweight TensorFlow integration for scoring retrieved candidates.
    """
    if not sim_scores:
        return []

    scores = tf.constant(sim_scores, dtype=tf.float32)
    confidences = tf.nn.softmax(scores)  # normalized confidences
    return confidences.numpy().tolist()


def build_index():
    # print("Loading embedding model...")
    # embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    print(f"Loading documents from {DOCS_DIR}...")
    docs = load_documents(DOCS_DIR)
    if not docs:
        raise ValueError(f"No .txt files found in {DOCS_DIR}")

    all_chunks = []
    metadata = []

    for doc in docs:
        chunks = chunk_text(doc["text"])
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            metadata.append(
                {
                    "doc_title": doc["title"],
                    "doc_path": doc["path"],
                    "category": doc["category"],
                    "chunk_id": i,
                    "text": chunk,
                }
            )

    print(f"Total chunks: {len(all_chunks)}")

    print("Embedding chunks with PyTorch model...")
    emb_tensors = get_embeddings(all_chunks)          # (N, H) torch.Tensor
    embeddings = emb_tensors.numpy()
    embeddings = normalize_embeddings(embeddings).astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, INDEX_PATH)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Index saved to {INDEX_PATH}")
    print(f"Metadata saved to {META_PATH}")


# -----------------------------
# RETRIEVAL + GENERATION
# -----------------------------

class RAGEngine:
    def __init__(self):
        # Embed component global now
        # print("Loading embedding model...")
        # self.embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

        print("Loading FAISS index...")
        if not os.path.exists(INDEX_PATH) or not os.path.exists(META_PATH):
            raise FileNotFoundError("Index or metadata not found. Run with --build_index first.")
        self.index = faiss.read_index(INDEX_PATH)

        with open(META_PATH, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        print("Loading generation model...")
        self.gen_pipe = pipeline(
            "text2text-generation",
            model=GEN_MODEL_NAME,
            tokenizer=GEN_MODEL_NAME,
            max_length=256,
        )

    def retrieve(self, query: str, category_filter: str = None) -> List[Tuple[Dict, float]]:
        q_emb_t = get_embeddings([query])       # (1, H)
        q_emb = q_emb_t.numpy()
        q_emb = normalize_embeddings(q_emb).astype("float32")

        scores, idxs = self.index.search(q_emb, TOP_K)
        scores = scores[0]
        idxs = idxs[0]

        # Convert FAISS scores to Python list for TF rescoring
        raw_scores = [float(s) for s in scores if s != -1.0]
        tf_confidences = tf_rescore_similarities(raw_scores)

        results = []
        conf_idx = 0
        for score, idx in zip(scores, idxs):
            if idx == -1:
                continue
            if score < SIMILARITY_THRESHOLD:
                continue

            meta = self.metadata[idx]
            if category_filter and meta["category"] != category_filter:
                continue
            
            # Get a TF-based confidence if available
            confidence = tf_confidences[conf_idx] if conf_idx < len(tf_confidences) else 0.0
            conf_idx += 1

            meta_with_conf = dict(meta)
            meta_with_conf["tf_confidence"] = float(confidence)

            results.append((meta_with_conf, float(score)))
        return results

    def generate_answer(self, query: str, retrieved: List[Tuple[Dict, float]]) -> str:
        if not retrieved:
            return (
                "I could not find reliable information in the current documents to answer this question confidently."
            )

        context_parts = []
        for meta, score in retrieved:
            ctx = f"[{meta['doc_title']} | {meta['category']} | score={score:.2f}]\n{meta['text']}"
            context_parts.append(ctx)

        context = "\n\n".join(context_parts)

        prompt = (
            "You are an enterprise assistant. Answer the question strictly based on the context below. "
            "Include specific details, numbers, and entities from the text. "
            "If the answer is not in the context, say you don't know.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n"
            "Answer:"
        )

        out = self.gen_pipe(prompt)[0]["generated_text"]
        return out.strip()


# -----------------------------
# EVALUATION
# -----------------------------

def load_eval_questions() -> List[Dict]:
    """
    You can customize this list.
    Each item:
      - question: str
      - must_contain: list of keywords that should appear in a correct answer
    """
    eval_data = [
        {
            "question": "What is the minimum password length required?",
            "must_contain": ["12", "characters"],
        },
        {
            "question": "How should employees connect remotely?",
            "must_contain": ["VPN", "multi-factor", "MFA"],
        },
        {
            "question": "What happens to devices after being idle?",
            "must_contain": ["auto-lock", "5 minutes"],
        },
    ]
    return eval_data


def evaluate_rag():
    engine = RAGEngine()
    eval_data = load_eval_questions()

    total = len(eval_data)
    correct = 0
    answered = 0

    for item in eval_data:
        q = item["question"]
        must_contain = [x.lower() for x in item["must_contain"]]

        print(f"\nQ: {q}")
        retrieved = engine.retrieve(q)
        answer = engine.generate_answer(q, retrieved)
        print(f"Answer: {answer}")

        if "I could not find reliable information" not in answer:
            answered += 1

        ans_lower = answer.lower()
        if all(kw in ans_lower for kw in must_contain):
            correct += 1
            print("-> Marked as CORRECT")
        else:
            print("-> Marked as INCORRECT")

    print("\n=== Evaluation Summary ===")
    print(f"Total questions: {total}")
    print(f"Answered (not fallback): {answered}")
    print(f"Correct (all keywords present): {correct}")
    if total > 0:
        print(f"Accuracy (keywords-based): {correct / total * 100:.1f}%")
    if answered > 0:
        print(f"Precision over answered: {correct / answered * 100:.1f}%")


# -----------------------------
# CLI
# -----------------------------

def main():
    parser = argparse.ArgumentParser(description="Enterprise Knowledge Guard - RAG Assistant")
    parser.add_argument(
        "--build_index",
        action="store_true",
        help="Build embeddings + FAISS index from docs/",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Interactive Q&A mode",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Run simple evaluation over curated questions",
    )
    args = parser.parse_args()

    if args.build_index:
        build_index()
    elif args.chat:
        engine = RAGEngine()
        print("\nEnterprise Knowledge Guard - Interactive Mode")
        print("Type your question, or 'exit' to quit.\n")
        while True:
            q = input("You: ").strip()
            if not q:
                continue
            if q.lower() in {"exit", "quit"}:
                break
            # you can add category filtering here if you want:
            retrieved = engine.retrieve(q)
            answer = engine.generate_answer(q, retrieved)
            print(f"\nAssistant: {answer}\n")
    elif args.eval:
        evaluate_rag()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
