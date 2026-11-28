import os
import re
from typing import Optional

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, EmailStr, Field

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY", "")
BASE_CLAIMED_SPOTS = int(os.getenv("BASE_CLAIMED_SPOTS", "358"))
TOTAL_SPOTS = int(os.getenv("TOTAL_SPOTS", "500"))

app = FastAPI(title="Lawyerx API", version="1.0.0")

# Allow your HTML frontend (local file, localhost, or live domain) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # We'll lock this to your live domain in Step 4
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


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
    # Legacy service_role JWTs require Authorization Bearer; new sb_secret_ keys use apikey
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


@app.get("/api/health")
async def health_check():
    return {"status": "ok", "service": "lawyerx-api"}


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
        raise HTTPException(status_code=400, detail="All 500 founding seats have been claimed.")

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
            detail="This email is already registered for Founding 500 early access.",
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