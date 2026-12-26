"""
FastAPI application for the Language Tutor Agent.

Routes:
- POST /session   — create or load a session
- POST /chat      — send a message, run the LangGraph agent, return reply
- GET  /sessions  — list sessions for the authenticated user
- GET  /health    — basic health check
- GET  /health/deps — dependency health (Pinecone, API keys)
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import hmac
import json
import os
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Annotated, Any, get_args

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage
from pinecone import Pinecone
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

from .auth import verify_token
from .config import auth_secret, cors_origins
from .exceptions import (
    AuthenticationError,
    DatabaseError,
    GraphExecutionError,
    SessionAccessDeniedError,
    SessionNotFoundError,
    TTSError,
    TutorError,
)
from .graph import graph_no_tts
from .text_utils import extract_text
from .logging_config import RequestIdMiddleware, RequestLoggingMiddleware, configure_logging, get_logger
from .schemas import (
    ActiveExercise,
    ChatRequest,
    DependencyHealthResponse,
    HealthResponse,
    MutationResponse,
    PracticeType,
    RenameRequest,
    SessionDetailResponse,
    SessionListItemResponse,
    SessionRequest,
    SessionResponse,
    TTSRequest,
)
from .sessions import (
    create_session,
    delete_session,
    init_db,
    load_session,
    list_sessions,
    rename_session,
    save_turn,
    set_audio_hash,
)
from .tools import init_vector_store
from . import tts
from .tts import synthesize_speech

load_dotenv()
configure_logging()
logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Middleware — order matters: outermost first
# ---------------------------------------------------------------------------

# Request ID middleware (adds X-Request-ID header + injects into logs)
app = None  # placeholder — we set it below after defining lifespan


# ---------------------------------------------------------------------------
# Startup / shutdown
# ---------------------------------------------------------------------------

_pinecone_index = None


async def _startup_pinecone() -> None:
    global _pinecone_index
    pinecone_api_key = os.getenv("PINECONE_API_KEY")
    gemini_api_key = os.getenv("GEMINI_API_KEY")

    if not pinecone_api_key or not gemini_api_key:
        logger.warning(
            "Missing PINECONE_API_KEY or GEMINI_API_KEY — "
            "vector retrieval will fail until configured."
        )
        return

    pc = Pinecone(api_key=pinecone_api_key)
    index_name = os.getenv("PINECONE_INDEX", "language-tutor")
    embedding_api_key = os.getenv("GOOGLE_EMBEDDING_API_KEY") or gemini_api_key

    try:
        _pinecone_index = await asyncio.to_thread(pc.Index, index_name)
        init_vector_store(_pinecone_index, embedding_api_key)
        logger.info("Connected to Pinecone index '%s'", index_name)
    except Exception as exc:
        logger.warning("Could not connect to Pinecone: %s", exc)
        logger.warning("Run 'python -m app.pinecone_setup' to create the index.")


def _check_auth_secret_strength() -> None:
    """Validate AUTH_SECRET length at startup (warn by default, fail if opted in)."""
    secret = auth_secret()
    secret_bytes = len(secret.encode("utf-8")) if secret else 0
    require_strong = os.getenv("REQUIRE_STRONG_AUTH_SECRET", "").lower() in ("true", "1", "yes")
    if secret_bytes < 32:
        msg = (
            f"AUTH_SECRET is shorter than 32 bytes ({secret_bytes} bytes). "
            "A 32+ byte secret is recommended for HMAC-SHA256 to ensure cryptographic security."
        )
        if require_strong:
            logger.error(msg, extra={"event": "weak_auth_secret_rejected", "secret_length": secret_bytes})
            raise RuntimeError(msg)
        logger.warning(msg, extra={"event": "weak_auth_secret_warning", "secret_length": secret_bytes})


def _check_process_concurrency() -> None:
    """Warn at startup if multiple worker processes are configured."""
    web_concurrency = os.getenv("WEB_CONCURRENCY")
    if web_concurrency:
        try:
            val = int(web_concurrency)
            if val > 1:
                logger.warning(
                    "WEB_CONCURRENCY is set to %d. The backend is designed to run as a single process (1 worker). "
                    "Multiple processes will break in-process session locks, semaphores, and rate-limiting.",
                    val,
                    extra={"event": "web_concurrency_warning", "web_concurrency": val},
                )
        except ValueError:
            pass


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Startup: initialize DB schema and Pinecone connection."""
    started_at = time.perf_counter()
    logger.info("Backend service startup started", extra={"event": "service_starting"})
    _check_auth_secret_strength()
    _check_process_concurrency()
    application.state.llm_semaphore = asyncio.Semaphore(LLM_CONCURRENCY)
    application.state.tts_semaphore = asyncio.Semaphore(TTS_CONCURRENCY)
    await asyncio.to_thread(init_db)
    logger.info("SQLite database initialized", extra={"event": "database_ready", "database": "sqlite"})
    await _startup_pinecone()
    logger.info(
        "Backend service is ready",
        extra={
            "event": "service_ready",
            "startup_duration_ms": round((time.perf_counter() - started_at) * 1000, 2),
            "pinecone_initialized": _pinecone_index is not None,
            "gemini_configured": bool(os.getenv("GEMINI_API_KEY")),
        },
    )
    yield
    logger.info("Backend service shutdown started", extra={"event": "service_stopping"})
    if _background_turns:
        await asyncio.gather(*list(_background_turns), return_exceptions=True)
    if _llm_executor and not getattr(_llm_executor, "_shutdown", False):
        _llm_executor.shutdown(wait=False)
    if _tts_executor and not getattr(_tts_executor, "_shutdown", False):
        _tts_executor.shutdown(wait=False)


# ---------------------------------------------------------------------------
# Concurrency bounds & worker pools (Issue #50, Phase 4)
# ---------------------------------------------------------------------------

LLM_CONCURRENCY = int(os.getenv("LLM_CONCURRENCY", "8"))
TTS_CONCURRENCY = int(os.getenv("TTS_CONCURRENCY", "8"))
MAX_REPLAY_TURNS = int(os.getenv("MAX_REPLAY_TURNS", "20"))

_llm_semaphore: asyncio.Semaphore | None = None
_llm_executor: ThreadPoolExecutor | None = None
_tts_semaphore: asyncio.Semaphore | None = None
_tts_executor: ThreadPoolExecutor | None = None
_background_turns: set[asyncio.Task[Any]] = set()
_session_locks: dict[str, asyncio.Lock] = {}
_session_lock_counts: dict[str, int] = {}


def _session_lock(session_id: str) -> asyncio.Lock:
    """Return the shared asyncio.Lock for the given session id."""
    return _session_locks.setdefault(session_id, asyncio.Lock())


@asynccontextmanager
async def _acquire_session_lock(session_id: str):
    """Acquire the per-session lock with refcounting, pruning it when no longer in use."""
    lock = _session_lock(session_id)
    _session_lock_counts[session_id] = _session_lock_counts.get(session_id, 0) + 1
    try:
        async with lock:
            yield lock
    finally:
        remaining = _session_lock_counts.get(session_id, 1) - 1
        if remaining <= 0:
            _session_lock_counts.pop(session_id, None)
            _session_locks.pop(session_id, None)
        else:
            _session_lock_counts[session_id] = remaining


def _get_llm_executor() -> ThreadPoolExecutor:
    global _llm_executor
    if _llm_executor is None or getattr(_llm_executor, "_shutdown", False):
        _llm_executor = ThreadPoolExecutor(max_workers=LLM_CONCURRENCY, thread_name_prefix="llm_worker")
    return _llm_executor


def _get_tts_executor() -> ThreadPoolExecutor:
    global _tts_executor
    if _tts_executor is None or getattr(_tts_executor, "_shutdown", False):
        _tts_executor = ThreadPoolExecutor(max_workers=TTS_CONCURRENCY, thread_name_prefix="tts_worker")
    return _tts_executor


def _get_llm_semaphore(request: Request | None = None) -> asyncio.Semaphore:
    if request is not None and hasattr(request.app.state, "llm_semaphore"):
        return request.app.state.llm_semaphore
    global _llm_semaphore
    if _llm_semaphore is None:
        _llm_semaphore = asyncio.Semaphore(LLM_CONCURRENCY)
    return _llm_semaphore


def _get_tts_semaphore(request: Request | None = None) -> asyncio.Semaphore:
    if request is not None and hasattr(request.app.state, "tts_semaphore"):
        return request.app.state.tts_semaphore
    global _tts_semaphore
    if _tts_semaphore is None:
        _tts_semaphore = asyncio.Semaphore(TTS_CONCURRENCY)
    return _tts_semaphore


def _rate_limit_key(request: Request) -> str:
    """Extract user 'sub' identifier for rate limiting, falling back to remote IP."""
    auth_header = request.headers.get("authorization")
    if auth_header and auth_header.startswith("Bearer "):
        token = auth_header.split(" ", 1)[1].strip()
        try:
            payload = verify_token(token)
            sub = payload.get("sub")
            if sub and isinstance(sub, str) and sub.strip():
                return f"user:{sub}"
        except Exception:
            pass
    return get_remote_address(request) or "anonymous"


limiter = Limiter(
    key_func=_rate_limit_key,
    default_limits=[os.getenv("DEFAULT_RATE_LIMIT", "100/minute")],
)
app = FastAPI(title="Language Tutor Agent", version="0.1.0", lifespan=lifespan)
app.state.limiter = limiter

# Now attach middleware
# CORS — allow frontend during development
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
)
# Middleware runs in reverse registration order. Request ID must be outermost
# so CORS preflight, request completion, and application logs share it.
app.add_middleware(SlowAPIMiddleware)
app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(RequestIdMiddleware)


# ---------------------------------------------------------------------------
# Global exception handlers
# ---------------------------------------------------------------------------

def _get_request_id(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


@app.exception_handler(TutorError)
async def tutor_error_handler(request: Request, exc: TutorError) -> JSONResponse:
    """Handle typed application errors with a consistent JSON shape."""
    logger.warning(
        "TutorError: %s (code=%s, status=%d)",
        exc.message, exc.code, exc.status_code,
        exc_info=(exc.status_code >= 500),
    )
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.message,
            "code": exc.code,
            "request_id": _get_request_id(request),
        },
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Handle FastAPI HTTPExceptions with request_id included."""
    code_map = {
        400: "bad_request",
        401: "authentication_error",
        403: "session_access_denied",
        404: "not_found",
        422: "validation_error",
        429: "rate_limit",
    }
    code = code_map.get(exc.status_code, "http_error")
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.detail,
            "code": code,
            "request_id": _get_request_id(request),
        },
    )


@app.exception_handler(RateLimitExceeded)
def rate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    """Handle slowapi rate limit exceeded errors with the standard envelope."""
    request_id = _get_request_id(request)
    logger.warning(
        "Rate limit exceeded: %s (path: %s)",
        exc.detail,
        request.url.path,
        extra={"event": "rate_limit_exceeded", "request_id": request_id, "path": request.url.path},
    )
    return JSONResponse(
        status_code=429,
        content={
            "detail": "Too many requests. Please take a breath and try again in a moment.",
            "code": "rate_limit",
            "request_id": request_id,
        },
        headers={"Retry-After": "60"},
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Handle Pydantic validation errors with sanitized field details (no raw user inputs)."""
    sanitized_errors = [
        {k: v for k, v in err.items() if k not in ("input", "ctx")}
        for err in exc.errors()
    ]
    logger.info("Validation error: %s", sanitized_errors)
    safe_errors = []
    for err in sanitized_errors:
        safe_err = {}
        for k, v in err.items():
            try:
                json.dumps(v)
                safe_err[k] = v
            except (TypeError, ValueError):
                safe_err[k] = str(v)
        safe_errors.append(safe_err)
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Something in the request wasn't quite right.",
            "code": "validation_error",
            "errors": safe_errors,
            "request_id": _get_request_id(request),
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all for unexpected errors — log the full traceback, return a friendly message."""
    logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Our tutor is having a moment. Please try again.",
            "code": "internal_error",
            "request_id": _get_request_id(request),
        },
    )


# ---------------------------------------------------------------------------
# Auth dependency
# ---------------------------------------------------------------------------

async def get_current_user(request: Request) -> dict[str, Any]:
    """Extract and verify JWT from Authorization header. Returns user info."""
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        raise AuthenticationError("Missing or invalid Authorization header")

    token = auth_header.removeprefix("Bearer ").strip()
    try:
        payload = verify_token(token)
        return payload
    except Exception as exc:
        logger.info("Token verification failed: %s", exc)
        raise AuthenticationError()


CurrentUser = Annotated[dict[str, Any], Depends(get_current_user)]


def _user_id(user: dict[str, Any]) -> str:
    """Extract the stable user identifier from the auth payload."""
    sub = user.get("sub")
    if not sub or not isinstance(sub, str) or not sub.strip():
        raise AuthenticationError("Missing or invalid user identity claim")
    return sub


async def _load_owned_session(session_id: str, user: dict[str, Any]) -> dict[str, Any]:
    """Load a session by ID and verify the authenticated user owns it.

    Raises:
        DatabaseError: if the DB operation fails.
        SessionNotFoundError: if the session doesn't exist.
        SessionAccessDeniedError: if the session belongs to a different user.

    Returns:
        The deserialized session dict.
    """
    try:
        session = await asyncio.to_thread(load_session, session_id)
    except Exception as exc:
        logger.exception("Failed to load session %s", session_id)
        raise DatabaseError() from exc

    if session is None:
        raise SessionNotFoundError()

    if session["user_id"] != _user_id(user):
        raise SessionAccessDeniedError()

    return session


# ---------------------------------------------------------------------------
# Message conversion helpers
# ---------------------------------------------------------------------------

def _dicts_to_messages(history: list[dict[str, Any]]) -> list:
    """Convert chat_history dicts to LangChain message objects."""
    messages = []
    for msg in history:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        else:
            messages.append(AIMessage(content=content))
    return messages


def _messages_to_dicts(messages: list) -> list[dict[str, Any]]:
    """Convert LangChain message objects to chat_history dicts."""
    chat_history = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            chat_history.append({"role": "user", "content": extract_text(msg.content)})
        elif isinstance(msg, AIMessage) and msg.content:
            chat_history.append({"role": "assistant", "content": extract_text(msg.content)})
    return chat_history


def _sse_event(event_type: str, **payload: Any) -> str:
    """Serialize one server-sent event without manual JSON interpolation."""
    return f"data: {json.dumps({'type': event_type, **payload})}\n\n"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.post("/session", response_model=SessionResponse)
async def create_or_load_session(
    body: SessionRequest,
    user: CurrentUser,
) -> dict[str, Any]:
    """Create a new session — always starts fresh (Issue #2)."""
    user_id = _user_id(user)
    try:
        session = await asyncio.to_thread(create_session, user_id, body.language, body.level)
    except Exception as exc:
        logger.exception("Failed to create session for user %s", user_id)
        raise DatabaseError() from exc

    return {
        "session_id": session["session_id"],
        "user_id": session["user_id"],
        "language": session["language"],
        "level": session["level"],
        "created_at": session["created_at"],
    }


def _active_exercise(exercise: dict) -> dict | None:
    if not exercise.get("active"):
        return None
    return ActiveExercise(
        prompt=exercise.get("prompt"), practice_type=exercise.get("practice_type")
    ).model_dump()


@app.delete("/session/{session_id}/exercise", response_model=MutationResponse)
async def end_exercise(session_id: str, user: CurrentUser):
    async with _acquire_session_lock(session_id):
        session = await _load_owned_session(session_id, user)
        saved = await asyncio.to_thread(
            save_turn, session_id, session["chat_history"], {"active": False}, session["mistake_log"]
        )
        if not saved:
            raise SessionNotFoundError()
    return {"ok": True}


@app.get("/session/{session_id}", response_model=SessionDetailResponse)
async def get_session(
    session_id: str,
    user: CurrentUser,
) -> dict[str, Any]:
    """Get a session by ID, including full chat history."""
    session = await _load_owned_session(session_id, user)

    return {
        "session_id": session["session_id"],
        "user_id": session["user_id"],
        "language": session["language"],
        "level": session["level"],
        "title": session.get("title", ""),
        "chat_history": session.get("chat_history", []),
        "active_exercise": _active_exercise(session.get("last_exercise") or {}),
        "created_at": session["created_at"],
        "updated_at": session["updated_at"],
    }


@app.get("/session/{session_id}/mistakes", response_model=list[dict[str, Any]])
async def get_mistakes(
    session_id: str,
    user: CurrentUser,
) -> list[dict[str, Any]]:
    """Return the mistake log for a session."""
    session = await _load_owned_session(session_id, user)
    return session.get("mistake_log", [])


@app.get("/sessions", response_model=list[SessionListItemResponse])
async def list_user_sessions(
    user: CurrentUser,
) -> list[dict[str, Any]]:
    """List all sessions for the authenticated user."""
    try:
        user_id = _user_id(user)
        sessions = await asyncio.to_thread(list_sessions, user_id)
    except Exception as exc:
        logger.exception("Failed to list sessions for user %s", user_id)
        raise DatabaseError() from exc

    return [
        {
            "session_id": s["session_id"],
            "user_id": s["user_id"],
            "language": s["language"],
            "level": s["level"],
            "title": s.get("title", ""),
            "mistake_count": int(s.get("mistake_count", 0)),
            "created_at": s["created_at"],
            "updated_at": s["updated_at"],
        }
        for s in sessions
    ]


def default_graph_runner(state: dict[str, Any]) -> dict[str, Any]:
    """Execute the LangGraph state graph."""
    return graph_no_tts.invoke(state)


def get_graph_runner(request: Request):
    """Dependency for injecting graph runner in tests or custom execution pipelines."""
    runner = getattr(request.app.state, "graph_runner", None)
    if runner is not None:
        return runner
    return default_graph_runner


async def _run_and_save_turn(
    session_id: str,
    user_id: str,
    user_message: str,
    practice_type: PracticeType | None,
    hint_request: bool,
    graph_runner: Any,
    request: Request | None,
    turn_id: str | None = None,
) -> tuple[dict, str, str | None]:
    """Execute LangGraph agent, extract final response, and persist complete turn in SQLite.

    Acquires the per-session lock first so overlapping turns on the same session
    serialize cleanly and reload fresh history from SQLite before graph execution.
    Runs as a shielded background task so client disconnects during the 5-50s graph
    execution do not abort LLM generation or drop SQLite turn history.
    Returns (completion metadata, final_reply, error_message).
    """
    completion: dict[str, Any] = {"intent": "chat", "practice_type": practice_type, "turn_id": turn_id}
    final_reply = ""
    try:
        async with _acquire_session_lock(session_id):
            fresh_session = await asyncio.to_thread(load_session, session_id)
            if not fresh_session:
                logger.warning("Session %s not found upon lock acquisition (deleted while queued)", session_id)
                return completion, "", "Session not found. It may have been deleted."

            full_history = fresh_session.get("chat_history", [])
            # A disconnected client can retry while the original graph is still running.
            # Check under the same session lock used to commit the original turn.
            if turn_id:
                for entry in reversed(full_history):
                    if entry.get("role") == "assistant" and entry.get("turn_id") == turn_id:
                        return entry["completion"], entry["content"], None

            replay_history = (
                full_history[-MAX_REPLAY_TURNS:]
                if len(full_history) > MAX_REPLAY_TURNS
                else full_history
            )
            messages = _dicts_to_messages(replay_history)
            messages.append(HumanMessage(content=user_message))

            state = {
                "user_id": user_id,
                "session_id": session_id,
                "language": fresh_session["language"],
                "level": fresh_session.get("level", "beginner"),
                "messages": messages,
                "last_exercise": fresh_session.get("last_exercise", {}),
                "intent": "chat",
                "mistake_log": fresh_session.get("mistake_log", [])[-50:],
                "speed": "normal",
                "practice_type": practice_type,
                "hint_request": hint_request,
            }

            llm_semaphore = _get_llm_semaphore(request)
            llm_executor = _get_llm_executor()
            graph_timeout = float(os.getenv("GRAPH_TIMEOUT_SECONDS", "90.0"))
            try:
                async with llm_semaphore:
                    if asyncio.iscoroutinefunction(graph_runner):
                        final_state = await asyncio.wait_for(graph_runner(state), timeout=graph_timeout)
                    else:
                        loop = asyncio.get_running_loop()
                        final_state = await asyncio.wait_for(
                            loop.run_in_executor(llm_executor, graph_runner, state),
                            timeout=graph_timeout,
                        )
            except asyncio.TimeoutError:
                logger.warning("Graph execution timed out for session %s (>=%.1fs)", session_id, graph_timeout)
                return completion, "", "The tutor took too long to respond. Please try again."
            except Exception as exc:
                logger.exception("Graph execution failed for session %s: %s", session_id, exc)
                return completion, "", "Our tutor is having a moment. Please try again."

            # Extract final reply and intent strictly from final_state
            # (reflecting guardrails, tool feedback formatting, and envelope cleanup)
            completion["intent"] = final_state.get("intent", "chat")
            for msg in reversed(final_state.get("messages", [])):
                if isinstance(msg, AIMessage) and msg.content:
                    final_reply = extract_text(msg.content)
                    break

            if not final_reply.strip():
                return completion, "", "The tutor gave an empty response. Please try again."

            exercise = final_state.get("last_exercise") or {}
            if completion["intent"] == "exercise_request" and exercise.get("active"):
                if exercise == fresh_session.get("last_exercise") and "prompt" in exercise:
                    return completion, "", "Could not replace the exercise. Please try again."
                mode = practice_type or exercise.get("practice_type")
                exercise = {**exercise, "prompt": final_reply, "practice_type": mode if mode in get_args(PracticeType) else None}
            completion["active_exercise"] = _active_exercise(exercise)
            completion["grade_status"] = final_state.get("grade_status")
            assistant: dict[str, Any] = {"role": "assistant", "content": final_reply}
            if turn_id:
                assistant.update(turn_id=turn_id, completion=completion)

            new_full_history = [
                *full_history,
                {"role": "user", "content": user_message},
                assistant,
            ]
            bounded_mistakes = final_state.get("mistake_log", [])[-50:]
            try:
                saved = await asyncio.to_thread(
                    save_turn,
                    session_id,
                    new_full_history,
                    exercise,
                    bounded_mistakes,
                )
                if not saved:
                    return completion, "", "Session not found."
            except Exception as exc:
                logger.exception("Failed to save session %s: %s", session_id, exc)
                return completion, "", "Unable to save this reply. Please try again."

            return completion, final_reply, None
    except Exception as exc:
        logger.exception("Unexpected error during _run_and_save_turn for session %s: %s", session_id, exc)
        return completion, "", "Our tutor is having a moment. Please try again."


@app.post("/chat")
@limiter.limit(lambda: os.getenv("CHAT_RATE_LIMIT", "20/minute"))
async def chat(
    request: Request,
    body: ChatRequest,
    user: CurrentUser,
    graph_runner: Any = Depends(get_graph_runner),
) -> StreamingResponse:
    """Process a user message through the LangGraph agent and stream the reply.

    Returns a Server-Sent Events stream with the following event types:
      data: {"type": "token", "content": "..."}   — incremental token
      data: {"type": "done", "intent": "..."}       — stream complete
      data: {"type": "error", "message": "..."}     — error occurred

    The frontend appends tokens to the chat bubble in real time.
    TTS is still synthesized separately via the /tts endpoint.
    """
    # Load session and verify ownership
    await _load_owned_session(body.session_id, user)
    user_id = _user_id(user)

    async def _event_generator() -> AsyncGenerator[str, None]:
        # Start background task with strong reference in _background_turns
        task = asyncio.create_task(
            _run_and_save_turn(
                session_id=body.session_id,
                user_id=user_id,
                user_message=body.message,
                practice_type=body.practice_type,
                hint_request=body.hint_request,
                turn_id=body.turn_id,
                graph_runner=graph_runner,
                request=request,
            )
        )
        _background_turns.add(task)
        task.add_done_callback(_background_turns.discard)

        try:
            completion, final_reply, error_message = await asyncio.shield(task)
        except asyncio.CancelledError:
            logger.info("Client disconnected during turn for session %s; background turn task continuing", body.session_id)
            raise

        if error_message:
            yield _sse_event("error", message=error_message)
            yield _sse_event("done", **completion)
            return

        # Stream the clean, post-processed reply token-by-token (words) for typing UX
        if final_reply:
            words = final_reply.split(" ")
            for i, word in enumerate(words):
                prefix = "" if i == 0 else " "
                token = prefix + word
                yield _sse_event("token", content=token)
                if i % 3 == 0:
                    await asyncio.sleep(0.01)

        # Send completion event
        yield _sse_event("done", **completion)

    gen = _event_generator()
    return StreamingResponse(
        gen,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable nginx buffering
        },
    )


@app.post("/session/{session_id}/tts", summary="Synthesize assistant-message audio")
@limiter.limit(lambda: os.getenv("TTS_RATE_LIMIT", "20/minute"))
async def synthesize_session_audio(
    request: Request,
    session_id: str,
    body: TTSRequest,
    user: CurrentUser,
) -> Response:
    """Synthesize speech for a specific assistant message (Issue #13).

    The frontend passes the message content in the request body so the backend
    can match the exact message and set audio_hash correctly, even if multiple
    concurrent TTS requests exist for the same session.

    Returns MP3 audio bytes directly. The audio is cached on disk so subsequent
    requests for the same text return instantly without calling the Gemini API.
    """
    session = await _load_owned_session(session_id, user)

    # Use the content passed by the frontend directly — this eliminates the
    # race condition where a stale TTS request loads an updated session and
    # picks the wrong "last assistant" message.
    content = body.content

    # Security check: Ensure content matches a recorded assistant message in this session.
    # Prevents unconstrained speech synthesis of arbitrary text (Denial-of-Wallet).
    from .text_utils import strip_for_matching
    target = strip_for_matching(content)
    has_matching_message = any(
        msg.get("role") in ("assistant", "agent") and strip_for_matching(msg.get("content", "")) == target
        for msg in session.get("chat_history", [])
    )
    if not has_matching_message:
        raise HTTPException(
            status_code=400,
            detail="Cannot synthesize audio for unrecorded message content",
        )

    try:
        loop = asyncio.get_running_loop()
        async with _get_tts_semaphore(request):
            result = await loop.run_in_executor(
                _get_tts_executor(), synthesize_speech, content, session["language"],
            )
    except Exception as exc:
        logger.exception("TTS synthesis failed for session %s", session_id)
        raise TTSError() from exc

    if result is None:
        raise TTSError("Speech synthesis returned no audio data")

    audio_bytes, media_type = result

    # Compute the audio hash from the content (matches cache key)
    from .tts import _build_tts_text, _get_cache_path
    tts_text = _build_tts_text(content, session["language"], "normal")
    cache_path = _get_cache_path(tts_text)
    audio_hash = cache_path.stem  # e.g. "a1b2c3d4e5f6g7h8"

    # Atomically set audio_hash via a single SQLite transaction to prevent
    # the read-then-write race that happens when two concurrent TTS requests
    # try to update chat_history simultaneously. (Issue #13 race condition)
    if media_type == "audio/mpeg":
        try:
            await asyncio.to_thread(set_audio_hash, session_id, audio_hash, content)
        except Exception as exc:
            logger.warning("TTS: Failed to persist audio_hash for session %s: %s", session_id, exc)
            # Non-fatal — audio still returned successfully

    return Response(
        content=audio_bytes,
        media_type=media_type,
        headers={
            "Content-Disposition": "inline",
            "Cache-Control": "private, no-cache",
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.get("/audio/{audio_hash}.mp3", summary="Replay cached MP3 audio")
async def get_cached_audio(
    audio_hash: str,
    user: CurrentUser,
) -> Response:
    """Serve a cached MP3 file by its hash. Requires valid JWT authentication."""
    # Validate format: SHA-256 hex prefix (16 chars), no path separators
    if not audio_hash.isalnum() or len(audio_hash) != 16:
        raise HTTPException(status_code=404, detail="Audio not found in cache")

    cache_path = (tts.AUDIO_CACHE_DIR / f"{audio_hash}.mp3").resolve()
    if not str(cache_path).startswith(str(tts.AUDIO_CACHE_DIR)):
        raise HTTPException(status_code=404, detail="Audio not found in cache")

    if not await asyncio.to_thread(cache_path.exists):
        raise HTTPException(status_code=404, detail="Audio not found in cache")

    return FileResponse(
        path=cache_path,
        media_type="audio/mpeg",
        headers={
            "Content-Disposition": "inline",
            "Cache-Control": "private, no-cache",
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.patch("/session/{session_id}", response_model=MutationResponse)
async def rename(
    session_id: str,
    body: RenameRequest,
    user: CurrentUser,
):
    """Rename a session (Issue #24)."""
    await _load_owned_session(session_id, user)
    try:
        await asyncio.to_thread(rename_session, session_id, body.title)
    except Exception as exc:
        logger.exception("Failed to rename session %s", session_id)
        raise DatabaseError() from exc
    return {"ok": True}


@app.delete("/session/{session_id}", response_model=MutationResponse)
async def remove_session(session_id: str, user: CurrentUser):
    """Delete a session (Issue #24)."""
    await _load_owned_session(session_id, user)
    try:
        await asyncio.to_thread(delete_session, session_id)
    except Exception as exc:
        logger.exception("Failed to delete session %s", session_id)
        raise DatabaseError() from exc
    return {"ok": True}


@app.get("/health", response_model=HealthResponse)
@limiter.exempt
async def health() -> dict[str, str]:
    return {"status": "ok"}


_deps_cache: dict[str, Any] = {}
_deps_cache_time: float = 0.0
_deps_cache_index_id: int | None = None
_DEPS_CACHE_TTL_SECONDS = 15.0


@app.get("/health/deps", response_model=DependencyHealthResponse)
async def health_deps(request: Request) -> dict[str, Any]:
    """Dependency health check — reports status of external services.

    Cached with a 15-second TTL to avoid denial-of-wallet / downstream quota exhaustion.
    """
    global _deps_cache, _deps_cache_time, _deps_cache_index_id

    internal_token = os.getenv("INTERNAL_HEALTH_TOKEN")
    header_token = request.headers.get("x-internal-token", "")
    force_refresh = (
        bool(internal_token)
        and hmac.compare_digest(header_token, internal_token)
    )

    now = time.monotonic()
    current_index_id = id(_pinecone_index)
    if (
        not force_refresh
        and (now - _deps_cache_time) < _DEPS_CACHE_TTL_SECONDS
        and _deps_cache_index_id == current_index_id
        and _deps_cache
    ):
        return dict(_deps_cache)

    status: dict[str, Any] = {"status": "ok", "dependencies": {}}

    # Check API keys
    status["dependencies"]["gemini_api_key"] = "configured" if os.getenv("GEMINI_API_KEY") else "missing"
    status["dependencies"]["google_embedding_api_key"] = "configured" if os.getenv("GOOGLE_EMBEDDING_API_KEY") else "not_set"

    # Check Pinecone connectivity
    pinecone_key = os.getenv("PINECONE_API_KEY")
    if pinecone_key and _pinecone_index is not None:
        try:
            stats = await asyncio.to_thread(_pinecone_index.describe_index_stats)
            status["dependencies"]["pinecone"] = "ok"
            status["dependencies"]["pinecone_vector_count"] = stats.get("total_vector_count", 0)
        except Exception as exc:
            status["dependencies"]["pinecone"] = "error"
            logger.warning("Pinecone health probe failed: %s", exc)
            status["dependencies"]["pinecone_error"] = "health check failed"
            status["status"] = "degraded"
    elif pinecone_key:
        status["dependencies"]["pinecone"] = "not_initialized"
        status["status"] = "degraded"
    else:
        status["dependencies"]["pinecone"] = "not_configured"

    _deps_cache = status
    _deps_cache_time = now
    _deps_cache_index_id = current_index_id
    return status
