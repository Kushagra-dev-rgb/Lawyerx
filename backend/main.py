import hashlib
import json
import os
import re
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import List, Optional

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, EmailStr, Field

# Always load backend/.env reliably regardless of working directory
load_dotenv(Path(__file__).resolve().parent / ".env")

SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY", "")
BASE_CLAIMED_SPOTS = int(os.getenv("BASE_CLAIMED_SPOTS", "358"))
TOTAL_SPOTS = int(os.getenv("TOTAL_SPOTS", "500"))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

# In-memory rate limiter (15 AI requests per 60s per IP) & insights cache (10 min TTL)
AI_RATE_LIMIT = 15
AI_RATE_WINDOW_SEC = 60
_rate_buckets: dict[str, deque] = defaultdict(deque)
_insights_cache: dict[str, tuple[float, dict]] = {}
INSIGHTS_CACHE_TTL_SEC = 600

app = FastAPI(title="Lawyerx API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://lwxyerup.netlify.app/"],  # Lock to your live Netlify/Cloudflare domain before launch
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def enforce_rate_limit(request: Request) -> None:
    ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    bucket = _rate_buckets[ip]
    while bucket and (now - bucket[0]) > AI_RATE_WINDOW_SEC:
        bucket.popleft()
    if len(bucket) >= AI_RATE_LIMIT:
        raise HTTPException(
            status_code=429,
            detail="Too many AI requests right now. Please wait a minute and try again.",
        )
    bucket.append(now)


def supabase_headers(extra: Optional[dict] = None) -> dict:
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        raise HTTPException(
            status_code=500,
            detail="Missing SUPABASE_URL or SUPABASE_SERVICE_KEY in backend/.env",
        )
    headers = {
        "apikey": SUPABASE_SERVICE_KEY,
        "Content-Type": "application/json",
    }
    if SUPABASE_SERVICE_KEY.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {SUPABASE_SERVICE_KEY}"
    if extra:
        headers.update(extra)
    return headers


async def get_db_signup_count() -> int:
    url = f"{SUPABASE_URL}/rest/v1/waitlist_signups?select=id"
    headers = supabase_headers({"Prefer": "count=exact", "Range": "0-0"})
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.get(url, headers=headers)
    if resp.status_code not in (200, 206):
        raise HTTPException(status_code=502, detail=f"Database error: {resp.text}")
    content_range = resp.headers.get("content-range", "*/0")
    try:
        return int(content_range.split("/")[-1])
    except ValueError:
        return 0


async def call_gemini(
    system_prompt: str,
    contents: list,
    temperature: float = 0.3,
    max_tokens: int = 700,
    json_mode: bool = False,
) -> str:
    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="Missing GEMINI_API_KEY in backend/.env",
        )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    gen_config: dict = {
        "temperature": temperature,
        "maxOutputTokens": max_tokens,
    }
    if json_mode:
        gen_config["responseMimeType"] = "application/json"

    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": gen_config,
    }

    try:
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(url, params={"key": GEMINI_API_KEY}, json=payload)
    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504,
            detail="The AI model took too long to respond. Please retry in a moment.",
        )
    except httpx.RequestError:
        raise HTTPException(
            status_code=502,
            detail="Could not reach the AI service. Check your internet connection.",
        )

    if resp.status_code == 429:
        raise HTTPException(
            status_code=429,
            detail="AI free-tier quota limit reached briefly. Please try again in 30 seconds.",
        )
    if resp.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail=f"AI provider error ({resp.status_code}): {resp.text[:240]}",
        )

    data = resp.json()
    try:
        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (KeyError, IndexError, TypeError):
        raise HTTPException(
            status_code=502,
            detail="AI returned an empty response. Try rephrasing your question.",
        )
    return text


# ---------- Request Models ----------

class WaitlistPayload(BaseModel):
    fullName: str = Field(..., min_length=2, max_length=120)
    email: EmailStr
    state: str = Field(..., min_length=2, max_length=80)
    city: str = Field(..., min_length=2, max_length=80)
    pincode: Optional[str] = ""
    practiceArea: str = Field(..., min_length=2, max_length=80)
    activeCases: str = Field(..., min_length=2, max_length=40)
    challenge: Optional[str] = ""


class ContactPayload(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    email: EmailStr
    message: str = Field(..., min_length=2, max_length=2000)


class ChatTurn(BaseModel):
    role: str = Field(..., pattern="^(user|model)$")
    text: str = Field(..., min_length=1, max_length=1500)


class ResearchRequest(BaseModel):
    message: str = Field(..., min_length=2, max_length=1500)
    history: List[ChatTurn] = Field(default_factory=list, max_length=8)
    caseContext: Optional[str] = Field(default=None, max_length=600)


class SupportRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    history: List[ChatTurn] = Field(default_factory=list, max_length=8)


class CaseItem(BaseModel):
    title: str
    cnr: str
    court: str
    stage: str
    status: str


class InsightsRequest(BaseModel):
    cases: List[CaseItem] = Field(..., min_length=1, max_length=20)
    activeFilter: str = "all"


# ---------- V1 Endpoints (Preserved) ----------

@app.get("/api/health")
async def health_check():
    return {
        "status": "ok",
        "service": "lawyerx-api",
        "version": "2.0.0",
        "ai_configured": bool(GEMINI_API_KEY),
        "model": GEMINI_MODEL,
    }


@app.get("/api/spots")
async def get_spots():
    db_count = await get_db_signup_count()
    claimed = min(TOTAL_SPOTS, BASE_CLAIMED_SPOTS + db_count)
    remaining = max(0, TOTAL_SPOTS - claimed)
    return {"claimed": claimed, "remaining": remaining, "total": TOTAL_SPOTS}


@app.post("/api/waitlist")
async def join_waitlist(payload: WaitlistPayload):
    pincode = (payload.pincode or "").strip()
    if pincode and not re.fullmatch(r"\d{6}", pincode):
        raise HTTPException(status_code=400, detail="Pincode must be 6 digits.")

    db_count = await get_db_signup_count()
    current_claimed = BASE_CLAIMED_SPOTS + db_count
    if current_claimed >= TOTAL_SPOTS:
        raise HTTPException(status_code=400, detail="All founding seats have been claimed.")

    seat_number = current_claimed + 1
    row = {
        "full_name": payload.fullName.strip(),
        "email": str(payload.email).strip().lower(),
        "state": payload.state.strip(),
        "city": payload.city.strip(),
        "pincode": pincode or None,
        "practice_area": payload.practiceArea.strip(),
        "active_cases": payload.activeCases.strip(),
        "challenge": (payload.challenge or "").strip() or None,
        "seat_number": seat_number,
    }

    url = f"{SUPABASE_URL}/rest/v1/waitlist_signups"
    headers = supabase_headers({"Prefer": "return=representation"})
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(url, headers=headers, json=row)

    if resp.status_code == 409 or "23505" in resp.text:
        raise HTTPException(
            status_code=409,
            detail="This email is already registered for Founding early access.",
        )
    if resp.status_code not in (200, 201):
        raise HTTPException(status_code=502, detail=f"Could not save signup: {resp.text}")

    return {
        "status": "ok",
        "seat": seat_number,
        "claimed": seat_number,
        "remaining": max(0, TOTAL_SPOTS - seat_number),
        "total": TOTAL_SPOTS,
    }


@app.post("/api/contact")
async def send_contact(payload: ContactPayload):
    row = {
        "name": payload.name.strip(),
        "email": str(payload.email).strip().lower(),
        "message": payload.message.strip(),
    }
    url = f"{SUPABASE_URL}/rest/v1/contact_messages"
    headers = supabase_headers({"Prefer": "return=minimal"})
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(url, headers=headers, json=row)

    if resp.status_code not in (200, 201, 204):
        raise HTTPException(status_code=502, detail=f"Could not save message: {resp.text}")

    return {"status": "ok", "message": "Message received."}


# ---------- V2 Real LLM Endpoints ----------

@app.post("/api/ai/research")
async def ai_legal_research(body: ResearchRequest, request: Request):
    enforce_rate_limit(request)

    system_prompt = (
        "You are Lawyerx AI, a concise legal research assistant built for practicing Indian advocates. "
        "Answer questions about Indian statutes, court procedures, and drafting checklists clearly and accurately. "
        "Where Indian criminal laws transitioned from IPC/CrPC/IEA to BNS/BNSS/BSA (2023/2024), mention the current provision alongside the legacy section when helpful. "
        "STRICT INTEGRITY RULE: Never invent or guess case citations, judgment dates, or section numbers—if you are not certain of an exact citation, explicitly say so and advise verifying against official India Code or eCourts records. "
        "Keep answers under 180 words, structured cleanly in plain text, and end with one short reminder to verify independently."
    )
    if body.caseContext:
        system_prompt += f"\nActive workspace matter context: {body.caseContext}"

    contents = [
        {"role": turn.role, "parts": [{"text": turn.text}]}
        for turn in body.history[-6:]
    ]
    contents.append({"role": "user", "parts": [{"text": body.message}]})

    reply = await call_gemini(system_prompt, contents, temperature=0.25, max_tokens=650)
    return {"reply": reply, "model": GEMINI_MODEL}


@app.post("/api/ai/support")
async def ai_support_chat(body: SupportRequest, request: Request):
    enforce_rate_limit(request)

    try:
        db_count = await get_db_signup_count()
        claimed = min(TOTAL_SPOTS, BASE_CLAIMED_SPOTS + db_count)
        remaining = max(0, TOTAL_SPOTS - claimed)
        spots_fact = f"Currently {remaining} of {TOTAL_SPOTS} founding seats remain ({claimed} claimed)."
    except Exception:
        spots_fact = f"Founding cohort is capped at {TOTAL_SPOTS} advocates."

    system_prompt = (
        "You are Lawyerx Support, a helpful, concise assistant on the Lawyerx website. "
        "Lawyerx is an AI-powered litigation workspace and CRM built for Indian lawyers (case management, court date tracking, client CRM, drafting assistance, and AI legal research). "
        f"{spots_fact} "
        "Founding members receive full beta premium access free with no credit card required, priority onboarding, a Founding Member badge, and direct roadmap influence. "
        "Users can reserve a seat via the Waitlist form on the page or email hello@lawyerx.in. "
        "Remind users never to share confidential client records in public forms. "
        "Keep answers friendly, accurate, and under 80 words."
    )

    contents = [
        {"role": turn.role, "parts": [{"text": turn.text}]}
        for turn in body.history[-6:]
    ]
    contents.append({"role": "user", "parts": [{"text": body.message}]})

    reply = await call_gemini(system_prompt, contents, temperature=0.35, max_tokens=260)
    return {"reply": reply, "model": GEMINI_MODEL}


@app.post("/api/ai/insights")
async def ai_dashboard_insights(body: InsightsRequest, request: Request):
    enforce_rate_limit(request)

    cache_key = hashlib.sha256(
        json.dumps([c.model_dump() for c in body.cases], sort_keys=True).encode()
    ).hexdigest()
    cached = _insights_cache.get(cache_key)
    if cached and (time.monotonic() - cached[0]) < INSIGHTS_CACHE_TTL_SEC:
        return {**cached[1], "cached": True}

    system_prompt = (
        "You are an Indian litigation practice analyst for Lawyerx. "
        "Analyze the provided docket matters and return ONLY valid JSON with this exact schema: "
        '{"headline": "one crisp sentence summary", "insights": [{"title": "3-5 word title", "detail": "1 concise actionable sentence", "priority": "high" | "medium" | "info"}]} '
        "Return exactly 3 insights grounded strictly in the provided matters—do not invent facts or dates not in the input."
    )
    user_content = json.dumps(
        {"filter": body.activeFilter, "matters": [c.model_dump() for c in body.cases]},
        ensure_ascii=False,
    )
    raw = await call_gemini(
        system_prompt,
        [{"role": "user", "parts": [{"text": user_content}]}],
        temperature=0.2,
        max_tokens=450,
        json_mode=True,
    )

    try:
        parsed = json.loads(raw)
        if not isinstance(parsed.get("insights"), list):
            raise ValueError("Invalid insights structure")
    except Exception:
        raise HTTPException(status_code=502, detail="Could not parse structured AI insights.")

    result = {
        "headline": parsed.get("headline", "Live AI analysis of your current chamber docket."),
        "insights": parsed["insights"][:3],
        "model": GEMINI_MODEL,
        "cached": False,
    }
    _insights_cache[cache_key] = (time.monotonic(), result)
    return result