"""Sentiment service gated by an on-chain usage license (Robinhood Chain).

Flow: wallet claims a license free on-chain -> activates it for a period by
paying the activation fee -> signs a message -> gets a token with quota.

The weights are public and always free to read; this service only meters who
gets served.

Run:
    uvicorn service.app:app --port 8099
Env:
    RPC_URL, LICENSE_ADDRESS, SECRET, MASS_HMAC_SECRET
    EN_ONNX / EN_TOKDIR / ZH_ONNX / ZH_TOKDIR
    PERIOD_QUOTA   calls granted per activation period (default 1000)
"""
import os, json, time, sqlite3, hmac, hashlib, threading
from pathlib import Path
from typing import Optional, List, Literal

import numpy as np
import onnxruntime as ort
import jwt
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel, Field
from transformers import AutoTokenizer
from web3 import Web3
from eth_account import Account
from eth_account.messages import encode_defunct

ROOT = Path(__file__).resolve().parents[1]
RPC_URL = os.environ.get("RPC_URL", "https://rpc.mainnet.chain.robinhood.com")
LICENSE_ADDRESS = os.environ.get("LICENSE_ADDRESS", "")
SECRET = os.environ.get("SECRET", "change-me")
MASS_HMAC_SECRET = os.environ.get("MASS_HMAC_SECRET", "")
DB_PATH = os.environ.get("DB_PATH", str(ROOT / "out" / "service.sqlite3"))
PERIOD_QUOTA = int(os.environ.get("PERIOD_QUOTA", "1000"))
PASS_TTL = int(os.environ.get("PASS_CACHE_TTL", "120"))

LICENSE_ABI = [{
    "inputs": [{"name": "wallet", "type": "address"}],
    "name": "isActive",
    "outputs": [{"name": "active", "type": "bool"}, {"name": "until", "type": "uint256"}],
    "stateMutability": "view", "type": "function"}]

MODELS = {
    "en": {"onnx": os.environ.get("EN_ONNX", str(ROOT / "out" / "en-v2-int8.onnx")),
           "tok": os.environ.get("EN_TOKDIR", str(ROOT / "out" / "en-v2-pruned"))},
    "zh": {"onnx": os.environ.get("ZH_ONNX", str(ROOT / "out" / "zh-v2-int8.onnx")),
           "tok": os.environ.get("ZH_TOKDIR", str(ROOT / "out" / "zh-v2-pruned"))},
}

LABELS = ["negative", "neutral", "positive"]

app = FastAPI(title="Mass AI Sentinel", version="1.1")
_cache: dict = {}
_db_lock = threading.Lock()


# ---------------------------------------------------------------- model
class Predictor:
    def __init__(self, cfg):
        self.tok = AutoTokenizer.from_pretrained(cfg["tok"])
        self.sess = ort.InferenceSession(cfg["onnx"], providers=["CPUExecutionProvider"])

    def __call__(self, texts: List[str], maxlen: int = 48):
        e = self.tok(texts, truncation=True, max_length=maxlen, padding="max_length",
                     return_tensors="np")
        logits = self.sess.run(None, {"input_ids": e["input_ids"],
                                      "attention_mask": e["attention_mask"]})[0]
        out = []
        for row in logits:
            z = np.exp(row - row.max()); p = z / z.sum()
            out.append({"label": LABELS[int(p.argmax())], "p": round(float(p.max()), 4),
                        "scores": {LABELS[i]: round(float(p[i]), 4) for i in range(3)}})
        return out


_predictors: dict = {}


def predictor(lang: str) -> Predictor:
    if lang not in _predictors:
        _predictors[lang] = Predictor(MODELS[lang])
    return _predictors[lang]


# ---------------------------------------------------------------- chain
_w3 = Web3(Web3.HTTPProvider(RPC_URL, request_kwargs={"timeout": 15}))


def onchain_license(address: str):
    """(active, until) straight from the contract, cached briefly."""
    key = address.lower()
    now = time.time()
    if key in _cache and now - _cache[key][0] < PASS_TTL:
        return _cache[key][1]
    if not LICENSE_ADDRESS:
        return (False, 0)
    c = _w3.eth.contract(address=Web3.to_checksum_address(LICENSE_ADDRESS), abi=LICENSE_ABI)
    active, until = c.functions.isActive(Web3.to_checksum_address(address)).call()
    res = (bool(active), int(until))
    _cache[key] = (now, res)
    return res


# ---------------------------------------------------------------- quotas
def db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("""CREATE TABLE IF NOT EXISTS accounts(
        address TEXT PRIMARY KEY, until INTEGER, remaining INTEGER, updated REAL)""")
    return conn


def grant(address: str, until: int):
    """Each activation period refreshes the quota; the old balance is kept if bigger."""
    q = PERIOD_QUOTA
    with _db_lock, db() as conn:
        row = conn.execute("SELECT until, remaining FROM accounts WHERE address=?",
                           (address.lower(),)).fetchone()
        if row and row[0] == until:
            return row[1]
        remaining = max(q, row[1]) if row and row[0] > until else q
        conn.execute("INSERT INTO accounts(address,until,remaining,updated) VALUES(?,?,?,?) "
                     "ON CONFLICT(address) DO UPDATE SET until=excluded.until, "
                     "remaining=excluded.remaining, updated=excluded.updated",
                     (address.lower(), until, remaining, time.time()))
    return remaining


def spend(address: str, n: int):
    with _db_lock, db() as conn:
        row = conn.execute("SELECT remaining FROM accounts WHERE address=?", (address.lower(),)).fetchone()
        if not row or row[0] < n:
            raise HTTPException(402, f"quota exhausted (need {n}, have {row[0] if row else 0})")
        conn.execute("UPDATE accounts SET remaining=remaining-?, updated=? WHERE address=?",
                     (n, time.time(), address.lower()))
        return row[0] - n


# ---------------------------------------------------------------- auth
class AccessReq(BaseModel):
    address: str
    message: Optional[str] = None
    signature: Optional[str] = None


class SentimentReq(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=64)
    lang: Literal["en", "zh"] = "en"


def require_token(authorization: Optional[str]) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "missing bearer token")
    try:
        claims = jwt.decode(authorization.split(" ", 1)[1], SECRET, algorithms=["HS256"])
    except jwt.PyJWTError as e:
        raise HTTPException(401, f"bad token: {e}")
    return claims["sub"]


# ---------------------------------------------------------------- routes
@app.get("/health")
def health():
    return {"ok": True, "chain": _w3.eth.chain_id if LICENSE_ADDRESS else None,
            "license": LICENSE_ADDRESS or None, "models": list(MODELS)}


@app.get("/v1/license/{address}")
def license_info(address: str):
    active, until = onchain_license(address)
    return {"address": address, "active": active, "until": until,
            "quota_per_period": PERIOD_QUOTA}


@app.post("/v1/access")
def access(req: AccessReq, x_mass_signature: Optional[str] = Header(None)):
    """Wallet signature from the user, or an HMAC assertion from Mass."""
    addr = Web3.to_checksum_address(req.address)
    if req.signature and req.message:
        try:
            signer = Account.recover_message(encode_defunct(text=req.message), signature=req.signature)
        except Exception:
            raise HTTPException(401, "bad signature")
        if signer.lower() != addr.lower():
            raise HTTPException(401, "signature does not match address")
    elif MASS_HMAC_SECRET and x_mass_signature:
        expect = hmac.new(MASS_HMAC_SECRET.encode(), addr.lower().encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expect, x_mass_signature):
            raise HTTPException(401, "bad Mass assertion")
    else:
        raise HTTPException(401, "wallet signature or Mass assertion required")

    active, until = onchain_license(addr)
    if not active:
        raise HTTPException(402, "license not active — activate it on Robinhood Chain first")
    remaining = grant(addr, until)
    token = jwt.encode({"sub": addr.lower(), "until": until, "iat": int(time.time()),
                        "exp": int(time.time()) + 7 * 86400}, SECRET, algorithm="HS256")
    return {"token": token, "until": until, "quota": remaining}


@app.post("/v1/sentiment")
def sentiment(req: SentimentReq, authorization: Optional[str] = Header(None)):
    addr = require_token(authorization)
    active, _ = onchain_license(addr)
    if not active:
        raise HTTPException(402, "license expired")
    spend(addr, len(req.texts))
    results = predictor(req.lang)(req.texts)
    return {"lang": req.lang, "results": results,
            "remaining": db().execute("SELECT remaining FROM accounts WHERE address=?",
                                      (addr,)).fetchone()[0]}


@app.get("/v1/usage")
def usage(authorization: Optional[str] = Header(None)):
    addr = require_token(authorization)
    row = db().execute("SELECT until, remaining FROM accounts WHERE address=?", (addr,)).fetchone()
    return {"address": addr, "until": row[0] if row else None, "remaining": row[1] if row else 0}
