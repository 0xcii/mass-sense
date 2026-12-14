"""Exercise the pass-gated API end to end (chain call stubbed)."""
import os, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["DB_PATH"] = tempfile.mktemp(suffix=".sqlite3")
os.environ["SECRET"] = "test-secret"
os.environ["PERIOD_QUOTA"] = "3"
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
from eth_account import Account
from eth_account.messages import encode_defunct
import service.app as appmod

holder = Account.create()
stranger = Account.create()
state = {"active": True, "until": 4_000_000_000}
appmod.onchain_license = lambda a: (state["active"], state["until"])
client = TestClient(appmod.app)

ok = []


def check(c, label, extra=""):
    ok.append(c)
    print(f"  {'OK  ' if c else 'BAD '} {label}{('  ' + str(extra)) if extra else ''}")


def access(acct):
    msg = f"Mass AI access\naddress:{acct.address}"
    sig = acct.sign_message(encode_defunct(text=msg)).signature.hex()
    if not sig.startswith("0x"):
        sig = "0x" + sig
    return client.post("/v1/access", json={"address": acct.address, "message": msg, "signature": sig})


r = access(holder)
check(r.status_code == 200, "holder gets a token", r.status_code)
token = r.json()["token"]
check(r.json()["quota"] == 3, "period quota granted", r.json()["quota"])

check(access(stranger).status_code == 200, "any wallet can request access (pass checked on chain)")

state["active"] = False
check(access(stranger).status_code == 402, "inactive license -> 402")
state["active"] = True

hdr = {"Authorization": f"Bearer {token}"}
r = client.post("/v1/sentiment", json={"texts": ["$AAPL surges on earnings beat"], "lang": "en"}, headers=hdr)
check(r.status_code == 200 and r.json()["results"][0]["label"] == "positive",
      "model call works behind the gate", r.json()["results"][0] if r.status_code == 200 else r.text[:80])
check(r.json()["remaining"] == 2, "quota decremented", r.json().get("remaining"))

r = client.post("/v1/sentiment", json={"texts": ["央行宣布降准", "公司财务造假被立案"], "lang": "zh"}, headers=hdr)
check(r.status_code == 200 and r.json()["remaining"] == 0, "zh model + batch of 2", r.json().get("remaining"))

r = client.post("/v1/sentiment", json={"texts": ["one more"], "lang": "en"}, headers=hdr)
check(r.status_code == 402, "quota exhausted -> 402")

check(client.post("/v1/sentiment", json={"texts": ["x"]}).status_code == 401, "no token -> 401")

state["active"] = True
bad_sig = "0x" + "11" * 65
r = client.post("/v1/access", json={"address": holder.address, "message": "x", "signature": bad_sig})
check(r.status_code == 401, "forged signature rejected")

check(client.get("/v1/usage", headers=hdr).json()["remaining"] == 0, "usage reflects spend")

state["until"] = state["until"] + 1
r2 = access(holder)
check(r2.status_code == 200 and r2.json()["quota"] == 3, "new period refreshes quota", r2.json().get("quota"))

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
