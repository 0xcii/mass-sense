"""Rebuild the v2 files from Robinhood Chain calldata and check the hashes.

This is the honest test of "it is on-chain": read only through the public RPC,
ignore every local copy, rebuild byte-for-byte, compare against MANIFEST.json.
"""
import json, hashlib, argparse
from pathlib import Path

from web3 import Web3

ROOT = Path(__file__).resolve().parents[1]
RPC = "https://rpc.mainnet.chain.robinhood.com"
MAGIC = b"RHM1"


def reassemble(txs):
    """txs: [{file, file_id, index, count, data_hex}] -> {file: bytes}"""
    files = {}
    for t in txs:
        raw = bytes.fromhex(t["data_hex"][2:] if t["data_hex"].startswith("0x") else t["data_hex"])
        if raw[:4] != MAGIC:
            raise ValueError(f"{t['file']} #{t['index']}: bad magic {raw[:4]!r}")
        fid, idx, cnt = raw[4], raw[5], raw[6]
        if idx != t["index"] or cnt != t["count"]:
            raise ValueError(f"header/index mismatch at {t['file']} #{t['index']}")
        files.setdefault(t["file"], {})[idx] = raw[8:]
    out = {}
    for name, parts in files.items():
        n = len(parts)
        if sorted(parts) != list(range(n)):
            raise ValueError(f"{name}: missing chunks {set(range(n)) - set(parts)}")
        out[name] = b"".join(parts[i] for i in range(n))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--manifest", default=str(ROOT / "out" / "deploy-rhc.json"))
    a = ap.parse_args()

    manifest = json.loads((ROOT / "release" / "v2" / "MANIFEST.json").read_text())
    expected = {f["name"]: f["sha256"] for f in manifest["files"]}

    if a.self_test:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from deploy_rhc import build
        files, plan, _ = build()
        txs = [{"file": p["file"], "file_id": p["file_id"], "index": p["index"],
                "count": p["count"], "data_hex": "0x" + p["data"].hex()} for p in plan]
    else:
        d = json.loads(Path(a.manifest).read_text())
        w3 = Web3(Web3.HTTPProvider(RPC, request_kwargs={"timeout": 60}))
        txs = []
        for t in d["txs"]:
            tx = w3.eth.get_transaction(t["tx"])
            txs.append({**t, "data_hex": tx["input"].hex() if hasattr(tx["input"], "hex") else tx["input"]})

    got = reassemble(txs)
    ok = True
    for name, sha in expected.items():
        if name not in got:
            print(f"  MISSING  {name}"); ok = False; continue
        h = hashlib.sha256(got[name]).hexdigest()
        good = h == sha
        ok &= good
        print(f"  {'OK  ' if good else 'FAIL'}  {name:22s} {len(got[name]):>9,} B  {h[:16]}…")
    print("\nVERIFIED: every file rebuilt from chain data matches the manifest"
          if ok else "\nMISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
