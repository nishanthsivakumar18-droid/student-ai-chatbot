from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from chatbot import get_answer, train_documents
from pypdf import PdfReader
import os

app = FastAPI()

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return FileResponse("templates/index.html")


@app.get("/status")
def status():
    return {"message": "Student AI Chatbot is running!"}


@app.get("/chat")
def chat(question: str):
    answer = get_answer(question)
    return {"answer": answer}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)

    # Save uploaded file
    with open(filepath, "wb") as buffer:
        buffer.write(await file.read())

    print(f"Uploaded: {file.filename}")

    reader = PdfReader(filepath)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    if text.strip() == "":
        return {
            "message": "No text found in PDF."
        }

    # Better chunking
    if "--------------------------------------------------" in text:

        chunks = [
            chunk.strip()
            for chunk in text.split("--------------------------------------------------")
            if chunk.strip()
        ]

    else:

        chunks = [
            chunk.strip()
            for chunk in text.split("\n\n")
            if chunk.strip()
        ]

    train_documents(chunks, file.filename)

    return {
        "message": "PDF uploaded successfully!",
        "filename": file.filename,
        "chunks": len(chunks)
    }


@app.get("/documents")
def get_documents():

    files = []

    for file in os.listdir(UPLOAD_FOLDER):

        if file.endswith(".pdf") or file.endswith(".txt"):
            files.append(file)

    return {
        "documents": files
    }


@app.delete("/documents")
def clear_documents():

    for file in os.listdir(UPLOAD_FOLDER):

        path = os.path.join(UPLOAD_FOLDER, file)

        if os.path.isfile(path):
            os.remove(path)

    return {
        "message": "All uploaded documents deleted successfully."
    }