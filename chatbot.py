import os
import pickle
import numpy as np

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

# ==============================
# Load Environment
# ==============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

load_dotenv(os.path.join(BASE_DIR, "api.env.txt"))

API_KEY = os.getenv("GROQ_API_KEY")

print("Loaded API Key:", repr(API_KEY))

client = Groq(api_key=API_KEY)

# ==============================
# AI Model
# ==============================

print("Loading AI model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

DATA_FILE = os.path.join(BASE_DIR, "trained_data.pkl")

documents = []
embeddings = np.empty((0,384))

# ==============================
# Load Previous Training
# ==============================

if os.path.exists(DATA_FILE):

    with open(DATA_FILE,"rb") as f:

        data = pickle.load(f)

        documents = data.get("documents",[])

        embeddings = np.array(
            data.get("embeddings",[])
        )

        if embeddings.size == 0:

            embeddings = np.empty((0,384))

    print("Previous Training Loaded.")

else:

    print("No Previous Training Found.")

print("Chatbot Ready!")

# ==============================
# Save Training
# ==============================

def save_training():

    data = {

        "documents":documents,

        "embeddings":embeddings

    }

    with open(DATA_FILE,"wb") as f:

        pickle.dump(data,f)

# ==============================
# Train Documents
# ==============================

def train_documents(new_documents,filename):

    global documents
    global embeddings

    if len(new_documents)==0:
        return

    new_vectors=[]

    for chunk in new_documents:

        documents.append({

            "file":filename,

            "text":chunk

        })

        vector=model.encode(chunk)

        new_vectors.append(vector)

    new_vectors=np.array(new_vectors)

    if embeddings.shape[0]==0:

        embeddings=new_vectors

    else:

        embeddings=np.vstack(

            (embeddings,new_vectors)

        )

    save_training()

    print("Training Completed")

    print("Total Chunks:",len(documents))
    # ==============================
# Answer Questions
# ==============================

def get_answer(question):

    global documents
    global embeddings

    question = question.strip()

    if question.lower() in ["hi", "hello", "hey"]:
        return "Hello! 👋 Upload one or more PDF files and ask me anything."

    if question.lower() in ["bye", "goodbye"]:
        return "Goodbye! Have a great day."

    if question.lower() in ["thanks", "thank you"]:
        return "You're welcome!"

    if len(documents) == 0:
        return "Please upload a PDF first."

    try:

        # Create question embedding
        question_embedding = model.encode(question)

        # Similarity search
        scores = np.dot(embeddings, question_embedding)

        # Top 5 matching chunks
        top_indices = np.argsort(scores)[-5:][::-1]

        context = ""

        source_files = set()

        added_chunks = set()

        for idx in top_indices:

            chunk = documents[idx]["text"]

            if chunk in added_chunks:
                continue

            added_chunks.add(chunk)

            context += chunk + "\n\n"

            source_files.add(
                documents[idx]["file"]
            )

        prompt = f"""
You are an AI Document Assistant.

Rules:

1. Answer ONLY from the given context.
2. Never invent information.
3. If the answer is not present, reply exactly:
"I could not find that information in the uploaded PDF."
4. If the user asks for a list, return a neat numbered list.
5. Keep answers short and accurate.

Context:

{context}

Question:

{question}

Answer:
"""

        response = client.chat.completions.create(

            model="llama-3.1-8b-instant",

            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],

            temperature=0.2,

            max_tokens=500

        )

        answer = response.choices[0].message.content.strip()

        if len(source_files) > 0:

            answer += "\n\n📄 Source: "

            answer += ", ".join(sorted(source_files))

        return answer

    except Exception as e:

        return f"Error: {str(e)}"