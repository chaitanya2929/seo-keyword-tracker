# main.py
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import pandas as pd, numpy as np
from io import StringIO
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from functools import lru_cache
import os, re

# ------------------ Env & Gemini client ------------------
ENV_PATH = Path(__file__).with_name(".env")
load_dotenv(dotenv_path=ENV_PATH)

GEMINI_KEY = os.getenv("GEMINI_API_KEY")
USE_AI = os.getenv("USE_AI", "true").lower() == "true"

print("GEMINI key loaded:", "YES" if GEMINI_KEY else "NO")
print("USE_AI:", USE_AI)

client = genai.Client(api_key=GEMINI_KEY) if GEMINI_KEY else None
GEN_MODEL = os.getenv("GEN_MODEL", "gemini-1.5-pro")

# ------------------ FastAPI app ------------------
app = FastAPI(title="SEO Keyword Tracker API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------ Health ------------------
@app.get("/")
def root():
    return {"ok": True}

@app.get("/health")
def health():
    return {"status": "up"}

@app.get("/ai-health")
def ai_health():
    if not client or not USE_AI:
        return {"ok": False, "error": "AI disabled or no GEMINI_API_KEY"}
    try:
        r = client.models.generate_content(model=GEN_MODEL, contents="Reply exactly: OK")
        return {"ok": True, "reply": (r.text or "").strip()}
    except Exception as e:
        return {"ok": False, "error": str(e)}

# ------------------ CSV Helper ------------------
def load_csv_bytes(b: bytes) -> pd.DataFrame:
    try:
        df = pd.read_csv(StringIO(b.decode("utf-8")))
    except Exception as e:
        raise HTTPException(400, f"CSV parse error: {e}")

    cols = {c.lower(): c for c in df.columns}
    need = {"keyword", "previous_rank", "current_rank"}
    if not need.issubset(cols.keys()):
        raise HTTPException(400, "CSV must contain: keyword, previous_rank, current_rank")

    df = df.rename(columns={
        cols["keyword"]: "keyword",
        cols["previous_rank"]: "previous_rank",
        cols["current_rank"]: "current_rank",
    })
    if "search_volume" in cols:
        df = df.rename(columns={cols["search_volume"]: "search_volume"})
    else:
        df["search_volume"] = np.nan

    df["keyword"] = df["keyword"].astype(str).str.strip()
    df["previous_rank"] = pd.to_numeric(df["previous_rank"], errors="coerce")
    df["current_rank"]  = pd.to_numeric(df["current_rank"],  errors="coerce")
    df = df.dropna(subset=["keyword", "previous_rank", "current_rank"])
    if df.empty:
        raise HTTPException(400, "No valid rows after parsing")
    return df

# ------------------ Rank Suggestions ------------------
def rule_suggest(curr: int, chg: int, drop_th: int, improve_th: int) -> str:
    if chg >= drop_th:
        return "Refresh content and add a few internal links."
    if chg > 0:
        return "Tighten title/meta and add a short FAQ block."
    if chg <= -improve_th:
        return "Nice gain—keep content fresh and tweak for CTR."
    return "No urgent risk—monitor weekly and make minor fixes."

def _shorten_one_line(text: str, max_words: int = 16, max_chars: int = 120) -> str:
    if not text:
        return ""
    first = re.split(r"[.!?\n]+", text.strip(), maxsplit=1)[0]
    words = first.split()
    if len(words) > max_words:
        first = " ".join(words[:max_words]) + "…"
    if len(first) > max_chars:
        first = first[:max_chars - 1].rstrip() + "…"
    if not first.endswith((".", "!", "…")):
        first += "."
    return first

@lru_cache(maxsize=2048)
def ai_suggest_cached(keyword: str, prev: int, curr: int, change: int) -> str:
    if not (client and USE_AI):
        return "AI off—using rule suggestion."
    prompt = f"""
You are a senior SEO consultant.

Return exactly ONE short sentence (<= 16 words, <= 120 characters) with:
- brief rationale + one concrete next step.

Context:
- Keyword: "{keyword}"
- Previous Rank: {prev}
- Current Rank: {curr}
- Rank Change: {change}

No emojis, no bullets, no extra text.
"""
    try:
        r = client.models.generate_content(model=GEN_MODEL, contents=prompt)
        return _shorten_one_line((r.text or "").strip())
    except Exception as e:
        print("AI Error:", type(e).__name__, str(e))
        return "Check on-page relevance and add one internal link."

# ------------------ Core Endpoint: /analyze ------------------
@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    drop_threshold: int = Form(3),
    improve_threshold: int = Form(2),
    brand_terms: str = Form(""),
    use_focus_score: bool = Form(True),
):
    df = load_csv_bytes(await file.read())

    # metrics
    df["change"] = df["current_rank"] - df["previous_rank"]
    df["status"] = np.where(
        df["change"] > 0, "🔻 Dropped",
        np.where(df["change"] < 0, "🔼 Improved", "➖ Same")
    )

    def sev(c: int) -> str:
        if c >= drop_threshold:          return "High"
        if c > 0:                        return "Medium"
        if c <= -improve_threshold:      return "Positive"
        return "Neutral"
    df["severity"] = df["change"].apply(lambda c: sev(int(c)))

    # brand tagging
    brand_set = {b.strip().lower() for b in brand_terms.split(",") if b.strip()}
    df["brand"] = df["keyword"].apply(
        lambda k: "Brand" if any(b in k.lower() for b in brand_set) else "Non-brand"
    )

    # suggestions
    def smart(row):
        if row["severity"] in ("High", "Medium"):
            s = ai_suggest_cached(
                row["keyword"], int(row["previous_rank"]),
                int(row["current_rank"]), int(row["change"])
            )
            if s and "AI off" not in s:
                return s
        return rule_suggest(int(row["current_rank"]), int(row["change"]),
                            drop_threshold, improve_threshold)

    df["suggestion"] = df.apply(smart, axis=1)

    # focus score
    if use_focus_score:
        vol = df["search_volume"].fillna(
            df["search_volume"].median() if df["search_volume"].notna().any() else 500
        )
        df["focus_score"] = (df["change"].clip(lower=0) + 1) * (vol / (vol.max() or 1))
    else:
        df["focus_score"] = df["change"].clip(lower=0) + 1

    # KPIs
    kpis = {
        "total": int(len(df)),
        "alerts": int((df["change"] >= drop_threshold).sum()),
        "improved": int((df["change"] <= -improve_threshold).sum()),
        "unchanged": int((df["change"] == 0).sum()),
    }

    # movers
    top_drops = df.sort_values("change", ascending=False).head(10).to_dict("records")
    top_gains = df.sort_values("change", ascending=True).head(10).to_dict("records")

    # summary
    worst = df.sort_values("change", ascending=False).iloc[0]
    best  = df.sort_values("change", ascending=True).iloc[0]
    summary = (
        f"Analyzed {len(df)} keywords. Drops ≥ {drop_threshold}: {kpis['alerts']}. "
        f"Improvements ≤ -{improve_threshold}: {kpis['improved']}. "
        f"Worst: '{worst['keyword']}' {int(worst['previous_rank'])} → {int(worst['current_rank'])} "
        f"(Δ +{int(worst['change'])}). "
        f"Best: '{best['keyword']}' {int(best['previous_rank'])} → {int(best['current_rank'])} "
        f"(Δ {int(best['change'])})."
    )

    buf = StringIO(); df.to_csv(buf, index=False)

    return {
        "kpis": kpis,
        "rows": df.to_dict("records"),
        "top_drops": top_drops,
        "top_gains": top_gains,
        "summary": summary,
        "csv": buf.getvalue(),
        "columns": list(df.columns),
    }

# ------------------ LLM Feature Schemas ------------------
class MetaTitleReq(BaseModel):
    keyword: str
    current_title: Optional[str] = ""
    brand: Optional[str] = ""
    count: int = Field(default=5, ge=1, le=8)
    max_len: int = Field(default=60, ge=30, le=70)

class ContentGapsReq(BaseModel):
    keyword: str
    our_page_text: str
    top_pages_text: List[str] = Field(default_factory=list)
    bullets: int = Field(default=8, ge=3, le=20)

class FAQReq(BaseModel):
    keyword: str
    intent_hint: Optional[str] = ""
    count: int = Field(default=6, ge=3, le=15)

class RewriteReq(BaseModel):
    text: str
    audience: Optional[str] = "general"
    tone: Optional[str] = "clear and persuasive"
    length: str = Field(default="short", pattern="^(short|medium|long)$")

def ai_or_fallback(prompt: str, fallback: str) -> str:
    if not (client and USE_AI):
        return fallback
    try:
        r = client.models.generate_content(model=GEN_MODEL, contents=prompt)
        return (r.text or "").strip()
    except Exception as e:
        print("AI Error:", type(e).__name__, str(e))
        return fallback

# ------------------ /ai/meta_titles ------------------
@app.post("/ai/meta_titles")
def meta_titles(req: MetaTitleReq):
    base_fallback = "\n".join([
        f"{req.keyword} | {req.brand}".strip(" |"),
        f"Best {req.keyword} Services {('| ' + req.brand) if req.brand else ''}".strip(),
        f"{req.keyword}: Pricing, Benefits & FAQs",
        f"{req.keyword} – Complete Guide",
        f"Top {req.keyword} Solutions for 2025"
    ])[:1000]

    prompt = f"""
You are an SEO copywriter. Create {req.count} meta title variations (max {req.max_len} chars each).
Primary keyword: "{req.keyword}"
Brand (optional): "{req.brand}"
Current title (reference): "{req.current_title}"

Rules:
- Put the keyword near the start.
- Make titles distinct, high CTR, no clickbait, plain text lines, no bullets or numbering.
- Each line alone as a title, <= {req.max_len} chars.
Return ONLY the titles, one per line.
"""
    out = ai_or_fallback(prompt, base_fallback)
    lines = [l.strip("-•* 0123456789.\t") for l in out.splitlines() if l.strip()]
    # trim length
    lines = [l[:req.max_len] for l in lines][:req.count]
    return {"titles": lines}

# ------------------ /ai/content_gaps ------------------
@app.post("/ai/content_gaps")
def content_gaps(req: ContentGapsReq):
    competitor_blob = "\n\n---\n\n".join(req.top_pages_text[:5])
    fallback = "- Add a concise definition near the top.\n- Include pricing/availability.\n- Add FAQs and internal links.\n- Provide step-by-step how-to.\n- Add schema (FAQ/HowTo) and last-updated note."
    prompt = f"""
You are an SEO strategist. Compare OUR page vs TOP pages and list {req.bullets} concise content gaps.

KEYWORD: {req.keyword}

OUR PAGE:
\"\"\"{req.our_page_text[:6000]}\"\"\"

TOP PAGES (combined excerpts):
\"\"\"{competitor_blob[:8000]}\"\"\"

Return bullet-style lines with specific missing elements (sections, entities, FAQs, examples, stats, schema).
No preface, no explanation—just the gap bullets.
"""
    out = ai_or_fallback(prompt, fallback)
    gaps = [g.strip(" -•\t") for g in out.splitlines() if g.strip()]
    return {"gaps": gaps[:req.bullets]}

# ------------------ /ai/faq ------------------
@app.post("/ai/faq")
def faq(req: FAQReq):
    fallback = [
        f"What is {req.keyword}?",
        f"How does {req.keyword} work?",
        f"Is {req.keyword} worth it?",
        f"How much does {req.keyword} cost?",
        f"How to choose {req.keyword}?",
        f"{req.keyword} vs alternatives?"
    ][:req.count]
    prompt = f"""
Generate {req.count} FAQ questions matching user intent for: "{req.keyword}".
Intent hint: "{req.intent_hint}"
Rules:
- Only questions, no answers.
- Mix informational and transactional intent.
- No numbering, one question per line.
"""
    out = ai_or_fallback(prompt, "\n".join(fallback))
    qs = [q.strip("-•\t ") for q in out.splitlines() if q.strip("?").strip()]
    # force question marks
    qs = [q if q.endswith("?") else (q + "?") for q in qs][:req.count]
    return {"faqs": qs}

# ------------------ /ai/rewrite_description ------------------
@app.post("/ai/rewrite_description")
def rewrite_description(req: RewriteReq):
    target_len = {"short": "50-80 words", "medium": "120-180 words", "long": "250-350 words"}[req.length]
    fallback = f"{req.text}\n\n(Rewrite suggestion: tighten sentences, front-load benefits, add a clear CTA for {req.audience}.)"
    prompt = f"""
Rewrite the following product/service description for the "{req.audience}" audience.
Tone: {req.tone}. Target length: {target_len}.
Make it scannable, with strong value props and a clear CTA. Avoid fluff.

TEXT:
\"\"\"{req.text[:6000]}\"\"\"

Return only the rewritten paragraph(s).
"""
    out = ai_or_fallback(prompt, fallback)
    return {"rewrite": out.strip()}
