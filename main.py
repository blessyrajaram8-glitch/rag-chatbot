import json
import os
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from rag_engine import RAGEngine, _get_active_model_name

load_dotenv()

MAX_FILE_SIZE = 25 * 1024 * 1024
MAX_FILES_PER_UPLOAD = 10
MAX_HISTORY_TURNS = 10


@dataclass
class ChatSession:
    engine: RAGEngine = field(default_factory=RAGEngine)
    history: List[Dict[str, str]] = field(default_factory=list)
    lock: threading.RLock = field(default_factory=threading.RLock)


app = FastAPI(title="AI CHATBOT API", version="2.0.0")
raw_origins = [
    origin.strip()
    for origin in os.getenv(
        "FRONTEND_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if origin.strip()
]
allowed_origins = list(dict.fromkeys(raw_origins))
for origin in raw_origins:
    if "://localhost" in origin:
        alt = origin.replace("://localhost", "://127.0.0.1", 1)
        if alt not in allowed_origins:
            allowed_origins.append(alt)
    elif "://127.0.0.1" in origin:
        alt = origin.replace("://127.0.0.1", "://localhost", 1)
        if alt not in allowed_origins:
            allowed_origins.append(alt)
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)

_sessions: Dict[str, ChatSession] = {}
_sessions_lock = threading.Lock()


def get_session(session_id: str) -> ChatSession:
    with _sessions_lock:
        if session_id not in _sessions:
            _sessions[session_id] = ChatSession()
        return _sessions[session_id]


def add_documents_to_session(
    session: ChatSession, documents: List[Tuple[str, bytes]]
) -> Dict[str, object]:
    with session.lock:
        return session.engine.add_documents(documents)


class HistoryTurn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=12000)


class AttachmentItem(BaseModel):
    name: str = Field(min_length=1, max_length=260)
    content: str = Field(default="", max_length=50000)
    type: str = Field(default="text", max_length=80)


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    question: str = Field(min_length=1, max_length=8000)
    history: Optional[List[HistoryTurn]] = None
    language: str = Field(default="auto", max_length=24)
    attachments: Optional[List[AttachmentItem]] = None


def _resolve_history(
    session: ChatSession, request_history: Optional[List[HistoryTurn]]
) -> List[Dict[str, str]]:
    if request_history is not None:
        return [
            {"role": item.role, "content": item.content}
            for item in request_history[-MAX_HISTORY_TURNS * 2 :]
        ]
    return session.history[-MAX_HISTORY_TURNS * 2 :]


@app.get("/api/health")
def health_check():
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    configured = bool(api_key and api_key != "your_groq_api_key_here")
    return {
        "status": "ok",
        "app_name": "AI CHATBOT",
        "groq_configured": configured,
        "model": _get_active_model_name(),
    }


@app.post("/api/documents/upload")
async def upload_documents(
    session_id: str = Form(..., min_length=1, max_length=128),
    files: List[UploadFile] = File(...),
):
    if not files:
        raise HTTPException(status_code=400, detail="Choose at least one PDF to upload.")
    if len(files) > MAX_FILES_PER_UPLOAD:
        raise HTTPException(
            status_code=400,
            detail=f"You can upload up to {MAX_FILES_PER_UPLOAD} PDFs at a time.",
        )

    documents = []
    try:
        for upload in files:
            filename = (upload.filename or "").strip()
            if not filename or not filename.lower().endswith(".pdf"):
                raise HTTPException(
                    status_code=400,
                    detail="Only files with a .pdf extension are supported for PDF indexing.",
                )
            content = await upload.read(MAX_FILE_SIZE + 1)
            if len(content) > MAX_FILE_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail=f"{filename} is larger than the 25 MB per-file limit.",
                )
            if not content.startswith(b"%PDF-"):
                raise HTTPException(
                    status_code=400,
                    detail=f"{filename} does not appear to be a valid PDF.",
                )
            documents.append((filename, content))

        session = get_session(session_id)
        result = await run_in_threadpool(add_documents_to_session, session, documents)
        return {
            "message": f"Added {len(result['documents'])} document(s) to your library.",
            **result,
        }
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail="The PDFs could not be processed. Please try again."
        ) from exc
    finally:
        for upload in files:
            await upload.close()


@app.post("/api/chat")
def chat(request: ChatRequest):
    session = get_session(request.session_id)
    attachments_payload = (
        [item.model_dump() for item in request.attachments]
        if request.attachments
        else None
    )
    with session.lock:
        active_history = _resolve_history(session, request.history)
        try:
            result = session.engine.answer(
                question=request.question,
                history=active_history,
                language=request.language,
                attachments=attachments_payload,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail="I couldn't generate an answer. Please try again."
            ) from exc

        session.history = [
            *active_history,
            {"role": "user", "content": request.question},
            {"role": "assistant", "content": result["answer"]},
        ][-MAX_HISTORY_TURNS * 2 :]
        return result


@app.post("/api/chat/stream")
def chat_stream(request: ChatRequest):
    session = get_session(request.session_id)
    attachments_payload = (
        [item.model_dump() for item in request.attachments]
        if request.attachments
        else None
    )

    with session.lock:
        active_history = _resolve_history(session, request.history)
        has_documents = session.engine.document_count > 0
        try:
            messages, sources = session.engine.prepare_prompt(
                question=request.question,
                history=active_history,
                language=request.language,
                attachments=attachments_payload,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail="Failed to prepare your prompt. Please try again."
            ) from exc

    temperature = 0.25 if has_documents else 0.4

    def event_stream():
        full_parts: List[str] = []
        try:
            yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"
            for delta in session.engine.stream_from_messages(
                messages=messages, temperature=temperature
            ):
                full_parts.append(delta)
                yield f"data: {json.dumps({'type': 'delta', 'content': delta})}\n\n"

            full_answer = "".join(full_parts)
            if not full_answer.strip():
                yield f"data: {json.dumps({'type': 'error', 'detail': 'Groq returned an empty answer. Please try again.'})}\n\n"
                return

            with session.lock:
                session.history = [
                    *active_history,
                    {"role": "user", "content": request.question},
                    {"role": "assistant", "content": full_answer},
                ][-MAX_HISTORY_TURNS * 2 :]

            yield f"data: {json.dumps({'type': 'done', 'answer': full_answer, 'sources': sources})}\n\n"
        except GeneratorExit:
            partial = "".join(full_parts).strip()
            if partial:
                with session.lock:
                    session.history = [
                        *active_history,
                        {"role": "user", "content": request.question},
                        {"role": "assistant", "content": partial},
                    ][-MAX_HISTORY_TURNS * 2 :]
            return
        except RuntimeError as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"
        except Exception:
            yield f"data: {json.dumps({'type': 'error', 'detail': 'I could not generate an answer. Please try again.'})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.delete("/api/session/{session_id}/messages")
def clear_session_messages(session_id: str):
    with _sessions_lock:
        session = _sessions.get(session_id)
    if session is not None:
        with session.lock:
            session.history.clear()
    return {"message": "Conversation messages cleared."}


@app.delete("/api/session/{session_id}")
def clear_session(session_id: str):
    with _sessions_lock:
        _sessions.pop(session_id, None)
    return {"message": "Session cleared."}
