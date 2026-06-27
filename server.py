"""
Math Storytelling RAG - Backend API Server
Run: python server.py
Then open index.html in your browser.
"""

from huggingface_hub import hf_hub_download
from llama_cpp import Llama
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from flask import Flask, request, jsonify
from flask_cors import CORS
import faiss
import spacy
import numpy as np
import webbrowser
import threading
import os

app = Flask(__name__)
CORS(app)

# =====================================================
# LOAD SPACY
# =====================================================

print("Loading spaCy...")
nlp = spacy.load("en_core_web_sm")

# =====================================================
# DOWNLOAD + LOAD LLM
# =====================================================

print("Downloading Llama 3.2 3B GGUF...")
model_path = hf_hub_download(
    repo_id="bartowski/Llama-3.2-3B-Instruct-GGUF",
    filename="Llama-3.2-3B-Instruct-Q4_K_M.gguf"
)

print("Loading model...")
llm = Llama(model_path=model_path, n_ctx=2048, verbose=False)
print("LLM Ready!")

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
# EMBEDDINGS + FAISS
# =====================================================

print("Loading embedding model...")
embedder = SentenceTransformer('all-MiniLM-L6-v2')

texts_to_embed = [
    f"Topic: {item['topic']} Concept: {item['concept_explanation']} Vocabulary: {', '.join(item['vocabulary'])}"
    for item in math_data
]
embeddings = embedder.encode(texts_to_embed, convert_to_numpy=True)

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)
print("FAISS Vector DB Ready!")

# =====================================================
# GLOBAL STORY MEMORY
# =====================================================

story_history = []

# =====================================================
# HELPERS
# =====================================================

def retrieve_math_context(query, selected_grade, top_k=1):
    eligible_indices = [i for i, item in enumerate(math_data) if item['grade_level'] <= selected_grade]
    query_embedding = embedder.encode([query], convert_to_numpy=True)
    subset_embeddings = embeddings[eligible_indices]
    temp_index = faiss.IndexFlatL2(subset_embeddings.shape[1])
    temp_index.add(subset_embeddings)
    distances, indices = temp_index.search(query_embedding, top_k)
    return [math_data[eligible_indices[idx]] for idx in indices[0]]

def extract_characters(text):
    doc = nlp(text)
    common = {"The","This","When","Then","Once","With","From","Into","Upon"}
    return list(set([ent.text for ent in doc.ents if ent.label_ == "PERSON" and ent.text not in common]))

def calculate_coherence(history_text, current_response):
    if not history_text.strip():
        return "N/A"
    emb1 = embedder.encode([history_text])
    emb2 = embedder.encode([current_response])
    score = cosine_similarity(emb1, emb2)[0][0]
    return f"{round(score * 100, 2)}%"

# =====================================================
# API ROUTES
# =====================================================

@app.route("/generate", methods=["POST"])
def generate():
    global story_history
    data = request.json
    user_prompt = data.get("prompt", "")
    grade_level = int(data.get("grade", 3))
    mode = data.get("mode", "rag")

    retrieved = retrieve_math_context(user_prompt, grade_level)
    concept = retrieved[0]
    conversation_context = "\n".join(story_history[-8:])

    if mode == "baseline":
        system_prompt = """You are a children's storyteller.
Continue the SAME story consistently. Keep it engaging and maintain character consistency.
Keep your response to 4-6 sentences. Do NOT use external math knowledge."""
        retrieval_info = None
    else:
        system_prompt = f"""You are an educational co-creative storyteller for children.
Continue the SAME story consistently. Maintain character consistency.
Use mathematical concepts naturally. Keep story engaging. 4-6 sentences only.

MATH RULES:
Topic: {concept['topic']}
Rule: {concept['concept_explanation']}
Vocabulary: {', '.join(concept['vocabulary'])}
Story Cue: {concept['storytelling_cue']}"""
        retrieval_info = {
            "topic": concept['topic'],
            "rule": concept['concept_explanation'],
            "vocabulary": concept['vocabulary'],
            "cue": concept['storytelling_cue']
        }

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"PREVIOUS STORY:\n{conversation_context}\n\nNEW USER INPUT:\n{user_prompt}"}
    ]

    response = llm.create_chat_completion(messages=messages, max_tokens=220, temperature=0.7)
    ai_response = response['choices'][0]['message']['content']

    story_history.append(f"USER: {user_prompt}")
    story_history.append(f"AI: {ai_response}")

    coherence = calculate_coherence(conversation_context, ai_response)
    characters = extract_characters(ai_response)

    return jsonify({
        "story": ai_response,
        "retrieval": retrieval_info,
        "coherence": coherence,
        "turns": len(story_history) // 2,
        "topic": concept['topic'],
        "vocabulary": concept['vocabulary'],
        "characters": characters
    })


@app.route("/reset", methods=["POST"])
def reset():
    global story_history
    story_history = []
    return jsonify({"status": "reset"})


# =====================================================
# LAUNCH
# =====================================================

def open_browser():
    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
    webbrowser.open(f"file:///{html_path}")

if __name__ == "__main__":
    print("\n✅ Server starting at http://localhost:5000")
    print("📖 Opening index.html in your browser...\n")
    threading.Timer(1.5, open_browser).start()
    app.run(port=5000, debug=False)
