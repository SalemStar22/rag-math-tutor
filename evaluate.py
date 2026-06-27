"""
evaluate.py — Baseline vs RAG Evaluation
=========================================
Runs both models on the same test prompts, computes metrics,
saves results to eval_results.json, then opens eval_dashboard.html.

Run: python evaluate.py
"""

from huggingface_hub import hf_hub_download
from llama_cpp import Llama
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import faiss
import spacy
import numpy as np
import json
import time
import re
import webbrowser
import os

# =====================================================
# MATH KNOWLEDGE BASE
# =====================================================

math_data = [
    {
        "id": "fractions",
        "topic": "Fractions",
        "grade_level": 3,
        "vocabulary": ["Numerator", "Denominator", "Half", "Equal parts"],
        "concept_explanation": "A fraction represents equal parts of a whole.",
        "storytelling_cue": "Use pizza, cakes, gems, or treasure maps."
    },
    {
        "id": "addition",
        "topic": "Addition and Subtraction",
        "grade_level": 2,
        "vocabulary": ["Sum", "Total", "Difference", "Leftover"],
        "concept_explanation": "Addition combines quantities while subtraction removes quantities.",
        "storytelling_cue": "Use forests, magical fruits, and treasure counting."
    },
    {
        "id": "ratios",
        "topic": "Ratios",
        "grade_level": 5,
        "vocabulary": ["Ratio", "Proportion", "For every"],
        "concept_explanation": "A ratio compares quantities between objects.",
        "storytelling_cue": "Use recipes, potions, or magical trading."
    },
    {
        "id": "geometry",
        "topic": "Basic Geometry",
        "grade_level": 4,
        "vocabulary": ["Triangle", "Square", "Circle", "Angle"],
        "concept_explanation": "Geometry studies shapes and their properties.",
        "storytelling_cue": "Use castles, shields, bridges, and maps."
    }
]

# =====================================================
# TEST PROMPTS  (prompt, grade, expected_topic)
# =====================================================

TEST_PROMPTS = [
    {
        "id": 1,
        "prompt": "Barnaby wants to divide 12 magical apples equally among his 4 forest friends.",
        "grade": 3,
        "expected_topic": "Fractions",
        "description": "Equal sharing / fractions"
    },
    {
        "id": 2,
        "prompt": "The dragon collected 45 gold coins but gave 17 to the village. How many does he have left?",
        "grade": 2,
        "expected_topic": "Addition and Subtraction",
        "description": "Subtraction / treasure"
    },
    {
        "id": 3,
        "prompt": "The wizard's potion recipe needs 2 drops of moonwater for every 3 petals of starflower.",
        "grade": 5,
        "expected_topic": "Ratios",
        "description": "Ratio / potions"
    },
    {
        "id": 4,
        "prompt": "Princess Elara needs to build a triangular shield and a square fortress for her kingdom.",
        "grade": 4,
        "expected_topic": "Basic Geometry",
        "description": "Geometry / shapes"
    },
    {
        "id": 5,
        "prompt": "The enchanted bakery made 24 cupcakes and wants to split them into equal groups for the elves.",
        "grade": 3,
        "expected_topic": "Fractions",
        "description": "Equal groups / fractions"
    },
]

# =====================================================
# METRICS
# =====================================================

def count_vocab_hits(text, vocab_list):
    """Count how many vocabulary words appear in the text."""
    text_lower = text.lower()
    hits = [word for word in vocab_list if word.lower() in text_lower]
    return hits, len(hits)

def count_sentences(text):
    sentences = re.split(r'[.!?]+', text.strip())
    return len([s for s in sentences if s.strip()])

def avg_sentence_length(text):
    words = text.split()
    sentences = count_sentences(text)
    return round(len(words) / max(sentences, 1), 1)

def calculate_coherence(text1, text2, embedder):
    if not text1.strip():
        return 0.0
    e1 = embedder.encode([text1])
    e2 = embedder.encode([text2])
    return float(cosine_similarity(e1, e2)[0][0])

def topic_relevance(response_text, concept, embedder):
    """Cosine similarity between response and the concept explanation."""
    ref = f"{concept['topic']} {concept['concept_explanation']} {' '.join(concept['vocabulary'])}"
    e1 = embedder.encode([response_text])
    e2 = embedder.encode([ref])
    return float(cosine_similarity(e1, e2)[0][0])

def readability_score(text):
    """Simple Flesch-Kincaid grade level approximation."""
    words = text.split()
    sentences = max(count_sentences(text), 1)
    syllables = sum(count_syllables(w) for w in words)
    if not words:
        return 0
    fk = 0.39 * (len(words) / sentences) + 11.8 * (syllables / len(words)) - 15.59
    return round(max(0, fk), 2)

def count_syllables(word):
    word = word.lower().strip(".,!?;:'\"")
    if len(word) <= 3:
        return 1
    count = len(re.findall(r'[aeiou]+', word))
    if word.endswith('e'):
        count -= 1
    return max(1, count)

# =====================================================
# LOAD MODELS
# =====================================================

def load_models():
    print("=" * 55)
    print("  MathTales Evaluation Suite")
    print("=" * 55)

    print("\n[1/4] Loading spaCy...")
    nlp = spacy.load("en_core_web_sm")

    print("[2/4] Downloading / loading LLM...")
    model_path = hf_hub_download(
        repo_id="bartowski/Llama-3.2-3B-Instruct-GGUF",
        filename="Llama-3.2-3B-Instruct-Q4_K_M.gguf"
    )
    llm = Llama(model_path=model_path, n_ctx=2048, verbose=False)
    print("      LLM ready.")

    print("[3/4] Loading embedding model...")
    embedder = SentenceTransformer('all-MiniLM-L6-v2')

    print("[4/4] Building FAISS index...")
    texts = [
        f"Topic: {d['topic']} Concept: {d['concept_explanation']} Vocabulary: {', '.join(d['vocabulary'])}"
        for d in math_data
    ]
    embeddings = embedder.encode(texts, convert_to_numpy=True)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    print("      FAISS ready.\n")

    return nlp, llm, embedder, embeddings, index

# =====================================================
# RETRIEVE
# =====================================================

def retrieve(query, grade, embedder, embeddings, index):
    eligible = [i for i, d in enumerate(math_data) if d['grade_level'] <= grade]
    qe = embedder.encode([query], convert_to_numpy=True)
    sub = embeddings[eligible]
    tmp = faiss.IndexFlatL2(sub.shape[1])
    tmp.add(sub)
    _, idxs = tmp.search(qe, 1)
    return math_data[eligible[idxs[0][0]]]

# =====================================================
# GENERATE
# =====================================================

def run_baseline(llm, prompt, history):
    ctx = "\n".join(history[-8:])
    messages = [
        {"role": "system", "content": (
            "You are a children's storyteller. Continue the SAME story consistently. "
            "Keep it engaging and maintain character consistency. "
            "Keep your response to 4-6 sentences. Do NOT use math vocabulary."
        )},
        {"role": "user", "content": f"PREVIOUS STORY:\n{ctx}\n\nNEW INPUT:\n{prompt}"}
    ]
    t0 = time.time()
    resp = llm.create_chat_completion(messages=messages, max_tokens=220, temperature=0.7)
    elapsed = round(time.time() - t0, 2)
    return resp['choices'][0]['message']['content'], elapsed

def run_rag(llm, prompt, concept, history):
    ctx = "\n".join(history[-8:])
    system = (
        f"You are an educational co-creative storyteller for children.\n"
        f"Continue the SAME story consistently. Maintain characters. "
        f"Use mathematical concepts naturally. 4-6 sentences only.\n\n"
        f"MATH RULES:\n"
        f"Topic: {concept['topic']}\n"
        f"Rule: {concept['concept_explanation']}\n"
        f"Vocabulary: {', '.join(concept['vocabulary'])}\n"
        f"Story Cue: {concept['storytelling_cue']}"
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"PREVIOUS STORY:\n{ctx}\n\nNEW INPUT:\n{prompt}"}
    ]
    t0 = time.time()
    resp = llm.create_chat_completion(messages=messages, max_tokens=220, temperature=0.7)
    elapsed = round(time.time() - t0, 2)
    return resp['choices'][0]['message']['content'], elapsed

# =====================================================
# EVALUATE
# =====================================================

def evaluate():
    nlp, llm, embedder, embeddings, index = load_models()

    results = []
    baseline_history = []
    rag_history = []

    print(f"Running evaluation on {len(TEST_PROMPTS)} prompts...\n")
    print("-" * 55)

    for i, test in enumerate(TEST_PROMPTS):
        print(f"[{i+1}/{len(TEST_PROMPTS)}] {test['description']}")

        concept = retrieve(test['prompt'], test['grade'], embedder, embeddings, index)

        # --- Baseline ---
        print(f"  → Baseline...", end=" ", flush=True)
        b_resp, b_time = run_baseline(llm, test['prompt'], baseline_history)
        baseline_history += [f"USER: {test['prompt']}", f"AI: {b_resp}"]
        print(f"done ({b_time}s)")

        # --- RAG ---
        print(f"  → RAG...", end=" ", flush=True)
        r_resp, r_time = run_rag(llm, test['prompt'], concept, rag_history)
        rag_history += [f"USER: {test['prompt']}", f"AI: {r_resp}"]
        print(f"done ({r_time}s)")

        # --- Metrics ---
        b_vocab_hits, b_vocab_count = count_vocab_hits(b_resp, concept['vocabulary'])
        r_vocab_hits, r_vocab_count = count_vocab_hits(r_resp, concept['vocabulary'])

        b_relevance = topic_relevance(b_resp, concept, embedder)
        r_relevance = topic_relevance(r_resp, concept, embedder)

        b_coherence = calculate_coherence(test['prompt'], b_resp, embedder)
        r_coherence = calculate_coherence(test['prompt'], r_resp, embedder)

        topic_correct = concept['topic'] == test['expected_topic']

        result = {
            "id": test['id'],
            "prompt": test['prompt'],
            "description": test['description'],
            "grade": test['grade'],
            "expected_topic": test['expected_topic'],
            "retrieved_topic": concept['topic'],
            "topic_correct": topic_correct,

            "baseline": {
                "response": b_resp,
                "latency_s": b_time,
                "vocab_hits": b_vocab_hits,
                "vocab_count": b_vocab_count,
                "vocab_total": len(concept['vocabulary']),
                "topic_relevance": round(b_relevance * 100, 2),
                "coherence": round(b_coherence * 100, 2),
                "sentence_count": count_sentences(b_resp),
                "avg_sentence_len": avg_sentence_length(b_resp),
                "readability_grade": readability_score(b_resp),
                "word_count": len(b_resp.split()),
            },
            "rag": {
                "response": r_resp,
                "latency_s": r_time,
                "vocab_hits": r_vocab_hits,
                "vocab_count": r_vocab_count,
                "vocab_total": len(concept['vocabulary']),
                "topic_relevance": round(r_relevance * 100, 2),
                "coherence": round(r_coherence * 100, 2),
                "sentence_count": count_sentences(r_resp),
                "avg_sentence_len": avg_sentence_length(r_resp),
                "readability_grade": readability_score(r_resp),
                "word_count": len(r_resp.split()),
            }
        }

        results.append(result)
        print(f"  ✓ Vocab hits — Baseline: {b_vocab_count}, RAG: {r_vocab_count}")
        print(f"    Relevance  — Baseline: {b_relevance:.2%}, RAG: {r_relevance:.2%}")
        print()

    # --- Summary ---
    avg_b_vocab = round(sum(r['baseline']['vocab_count'] for r in results) / len(results), 2)
    avg_r_vocab = round(sum(r['rag']['vocab_count'] for r in results) / len(results), 2)
    avg_b_rel   = round(sum(r['baseline']['topic_relevance'] for r in results) / len(results), 2)
    avg_r_rel   = round(sum(r['rag']['topic_relevance'] for r in results) / len(results), 2)
    avg_b_coh   = round(sum(r['baseline']['coherence'] for r in results) / len(results), 2)
    avg_r_coh   = round(sum(r['rag']['coherence'] for r in results) / len(results), 2)
    avg_b_lat   = round(sum(r['baseline']['latency_s'] for r in results) / len(results), 2)
    avg_r_lat   = round(sum(r['rag']['latency_s'] for r in results) / len(results), 2)
    retrieval_acc = round(sum(1 for r in results if r['topic_correct']) / len(results) * 100, 1)

    summary = {
        "total_prompts": len(results),
        "retrieval_accuracy": retrieval_acc,
        "avg_vocab_hits":      {"baseline": avg_b_vocab, "rag": avg_r_vocab},
        "avg_topic_relevance": {"baseline": avg_b_rel,   "rag": avg_r_rel},
        "avg_coherence":       {"baseline": avg_b_coh,   "rag": avg_r_coh},
        "avg_latency_s":       {"baseline": avg_b_lat,   "rag": avg_r_lat},
    }

    output = {"summary": summary, "results": results}

    print("=" * 55)
    print("  EVALUATION COMPLETE")
    print("=" * 55)
    print(f"  Retrieval Accuracy : {retrieval_acc}%")
    print(f"  Avg Vocab Hits     : Baseline {avg_b_vocab}  →  RAG {avg_r_vocab}")
    print(f"  Avg Topic Relevance: Baseline {avg_b_rel}%  →  RAG {avg_r_rel}%")
    print(f"  Avg Coherence      : Baseline {avg_b_coh}%  →  RAG {avg_r_coh}%")
    print(f"  Avg Latency        : Baseline {avg_b_lat}s  →  RAG {avg_r_lat}s")

    # --- Inject results into the dashboard HTML ---
    base_dir  = os.path.dirname(os.path.abspath(__file__))
    dash_path = os.path.join(base_dir, "eval_dashboard.html")

    with open(dash_path, "r", encoding="utf-8") as f:
        html = f.read()

    # Replace the placeholder script tag with embedded data
    json_str = json.dumps(output, ensure_ascii=False)
    inject = f'<script id="eval-data">var EVAL_DATA = {json_str};</script>'

    # Remove any previously injected data block
    import re as _re
    html = _re.sub(r'<script id="eval-data">.*?</script>\n?', '', html, flags=_re.DOTALL)

    # Insert BEFORE the first <script> tag so EVAL_DATA is defined before any JS
    html = _re.sub(r'(<script(?!\s+id="eval-data"))', f'{inject}\n\\1', html, count=1)

    with open(dash_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\n  Dashboard updated: eval_dashboard.html")
    print(f"  Opening in browser...\n")

    webbrowser.open(f"file:///{dash_path}")


if __name__ == "__main__":
    evaluate()