"""
FastAPI backend for the RAG application.
Provides auth, document upload, querying, and history APIs.
"""
import os
import uuid
from datetime import datetime, timedelta

from logger import server_logger as logger

from fastapi import FastAPI, HTTPException, Depends, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

import bcrypt
from jose import jwt, JWTError
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from config import Config
from db import MongoVectorService
from ingest import PDFIngestionPipeline
from retriever import run_agent



# ── Setup ──────────────────────────────────────────────────────

# Logging is handled by logger.py
app = FastAPI(title="MasterRAG", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Auth security
security = HTTPBearer(auto_error=False)

# Shared DB service
db_service = MongoVectorService()

# ── Auth Helpers ───────────────────────────────────────────────

def hash_password(password: str) -> str:
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(password.encode('utf-8'), salt).decode('utf-8')


def verify_password(password: str, hashed: str) -> bool:
    return bcrypt.checkpw(password.encode('utf-8'), hashed.encode('utf-8'))


def create_token(user_id: str, username: str, email: str) -> str:
    payload = {
        "sub": user_id,
        "username": username,
        "email": email,
        "exp": datetime.utcnow() + timedelta(hours=Config.JWT_EXPIRE_HOURS)
    }
    return jwt.encode(payload, Config.JWT_SECRET, algorithm=Config.JWT_ALGORITHM)


def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    if credentials is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        payload = jwt.decode(
            credentials.credentials, 
            Config.JWT_SECRET, 
            algorithms=[Config.JWT_ALGORITHM]
        )
        return {
            "user_id": payload["sub"],
            "username": payload["username"],
            "email": payload["email"]
        }
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid or expired token")


# ── Request Models ─────────────────────────────────────────────

class RegisterRequest(BaseModel):
    username: str
    email: str
    password: str

class LoginRequest(BaseModel):
    email: str
    password: str

class QueryRequest(BaseModel):
    query: str
    apply_fact_check: bool = True

# ── Auth Routes ────────────────────────────────────────────────

@app.post("/api/register")
async def register(req: RegisterRequest):
    # Check if user already exists
    existing = db_service.get_user_by_email(req.email)
    if existing:
        raise HTTPException(status_code=400, detail="Email already registered")
    
    hashed = hash_password(req.password)
    user = db_service.create_user(req.username, req.email, hashed)
    token = create_token(user["user_id"], user["username"], user["email"])
    
    return {
        "token": token,
        "username": user["username"],
        "email": user["email"]
    }


@app.post("/api/login")
async def login(req: LoginRequest):
    user = db_service.get_user_by_email(req.email)
    if not user or not verify_password(req.password, user["password"]):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    
    token = create_token(user["_id"], user["username"], user["email"])
    return {
        "token": token,
        "username": user["username"],
        "email": user["email"]
    }


# ── Document Routes ────────────────────────────────────────────

@app.post("/api/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    user: dict = Depends(get_current_user)
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    logger.info(f"Uploading and ingesting document: {file.filename} for user: {user['username']}")
    
    # Save uploaded file temporarily
    file_id = str(uuid.uuid4())
    upload_path = Config.UPLOAD_DIR / f"{file_id}_{file.filename}"
    
    try:
        with open(upload_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        # Run ingestion pipeline
        pipeline = PDFIngestionPipeline()
        pipeline.process_pdf(str(upload_path), user_id=user["user_id"])
        
        return {
            "message": f"Document '{file.filename}' uploaded and ingested successfully",
            "file_id": file_id,
            "file_name": file.filename
        }
        
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")
    finally:
        # Cleanup temp file
        if upload_path.exists():
            os.remove(upload_path)


@app.get("/api/documents")
async def list_documents(user: dict = Depends(get_current_user)):
    docs = db_service.get_user_documents(user["user_id"])
    # Convert datetime objects for JSON serialization
    for doc in docs:
        if "uploaded_at" in doc and isinstance(doc["uploaded_at"], datetime):
            doc["uploaded_at"] = doc["uploaded_at"].isoformat()
    return {"documents": docs}


# ── Query Route ────────────────────────────────────────────────

@app.post("/api/query")
async def query_rag(req: QueryRequest, user: dict = Depends(get_current_user)):
    try:
        # Get user's recent history for context
        history_records = db_service.get_query_history(user["user_id"], limit=3)
        history = [
            {"question": h["query"], "answer": h["answer"]} 
            for h in reversed(history_records)
        ]
        
        logger.info(f"Processing query for user {user['username']}: {req.query[:50]}...")
        
        # Run the RAG agent
        result = run_agent(
            query=req.query,
            user_id=user["user_id"],
            history=history,
            context=""
        )
        
        answer = result["answer"]
        
        # Save to history
        db_service.save_query_history(
            user_id=user["user_id"],
            query=req.query,
            answer=answer,
            chunks=result.get("context", "").split("\n\n") if result.get("context") else [],
            fact_checked=req.apply_fact_check
        )
        
        return {
            "answer": answer,
            "query": req.query,
            "fact_checked": req.apply_fact_check
        }
        
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


# ── History Route ──────────────────────────────────────────────

@app.get("/api/history")
async def get_history(user: dict = Depends(get_current_user)):
    records = db_service.get_query_history(user["user_id"])
    # Convert datetime objects
    for r in records:
        if "timestamp" in r and isinstance(r["timestamp"], datetime):
            r["timestamp"] = r["timestamp"].isoformat()
    return {"history": records}


# ── Static Files & SPA ─────────────────────────────────────────

# Mount static files
app.mount("/static", StaticFiles(directory=str(Config.STATIC_DIR)), name="static")

@app.get("/")
async def serve_index():
    return FileResponse(str(Config.STATIC_DIR / "index.html"))

@app.get("/dashboard")
async def serve_dashboard():
    return FileResponse(str(Config.STATIC_DIR / "dashboard.html"))


# ── Run ────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
