"""Deploy the v2 model files to Robinhood Chain as raw calldata.

No contract, no storage slots: each chunk is a 0-value self-transfer whose
calldata carries an 8-byte header plus the bytes. Full nodes keep the blocks,
so the data is as permanent as the chain, and `verify_rhc.py` can rebuild it.

  python deploy_rhc.py --dry-run          # price it, send nothing
  PRIVATE_KEY=0x... python deploy_rhc.py  # broadcast
"""
import os, json, hashlib, argparse, time
from pathlib import Path

from web3 import Web3
from eth_account import Account

ROOT = Path(__file__).resolve().parents[1]
RELEASE = Path(os.environ.get("RELEASE", str(ROOT / "release" / "v2")))
RPC = os.environ.get("RPC", "https://rpc.mainnet.chain.robinhood.com")
ETH_USD = float(os.environ.get("ETH_USD", "1476.75"))

MAGIC = b"RHM1"          # 4 bytes
CHUNK = 64_000           # sequencer rejects >~96 KB calldata ("oversized data"), 64 KB verified


def header(file_id, idx, count):
    return MAGIC + bytes([file_id, idx, count, 0])


def build():
    files = sorted(p for p in RELEASE.iterdir() if p.name != "MANIFEST.json")
    plan, n = [], 0
    for fid, p in enumerate(files):
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        parts = [raw[i:i + CHUNK] for i in range(0, len(raw), CHUNK)]
        for idx, part in enumerate(parts):
            plan.append({"file": p.name, "file_id": fid, "sha256": sha,
                         "index": idx, "count": len(parts),
                         "data": header(fid, idx, len(parts)) + part})
            n += len(part)
    return files, plan, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--release", default=None)
    a = ap.parse_args()

    global RELEASE
    if a.release:
        RELEASE = Path(a.release).resolve()
    files, plan, payload_bytes = build()
    w3 = Web3(Web3.HTTPProvider(RPC, request_kwargs={"timeout": 60}))
    gp = w3.eth.gas_price
    per_byte = 40.24  # measured on this chain, 2026-12-14

    print(f"chain {w3.eth.chain_id}  block {w3.eth.block_number}  gasPrice {gp/1e9:.4f} gwei")
    print(f"{len(files)} files -> {payload_bytes:,} payload bytes -> {len(plan)} transactions\n")
    for p in plan:
        print(f"  {p['file']:22s} chunk {p['index']+1}/{p['count']}  "
              f"{len(p['data']):>7,} B")

    gas = payload_bytes * per_byte + len(plan) * 21_000
    eth_cost = gas * gp / 1e18
    print(f"\nestimated: {gas/1e6:.1f}M gas -> {eth_cost:.6f} ETH = ${eth_cost*ETH_USD:.2f}")

    if a.dry_run:
        print("dry run: nothing broadcast")
        return

    key = os.environ.get("PRIVATE_KEY")
    if not key:
        raise SystemExit("PRIVATE_KEY not set — refusing to guess a key")
    acct = Account.from_key(key)
    bal = w3.eth.get_balance(acct.address)
    print(f"\nsender {acct.address}  balance {bal/1e18:.6f} ETH")
    if bal < eth_cost * 1e18 * 1.3:
        raise SystemExit(f"balance too low: need ~{eth_cost*1.3:.6f} ETH")

    sent = []
    nonce = w3.eth.get_transaction_count(acct.address)
    for p in plan:
        data = p["data"]
        tx = {"to": acct.address, "value": 0, "data": data, "chainId": w3.eth.chain_id,
              "nonce": nonce, "gas": int(len(data) * 45 + 30_000),
              "maxFeePerGas": int(gp * 2), "maxPriorityFeePerGas": 0}
        signed = acct.sign_transaction(tx)
        h = w3.eth.send_raw_transaction(signed.raw_transaction)
        r = w3.eth.wait_for_transaction_receipt(h, timeout=180)
        fee = r["gasUsed"] * (r.get("effectiveGasPrice") or gp)
        print(f"  {p['file']} #{p['index']}  {h.hex()}  status={r['status']}  "
              f"gas={r['gasUsed']:,}  fee={fee/1e18:.6f} ETH")
        sent.append({**{k: v for k, v in p.items() if k != "data"},
                     "tx": h.hex(), "gasUsed": r["gasUsed"], "feeWei": fee})
        nonce += 1

    total_fee = sum(s["feeWei"] for s in sent)
    out = {"chainId": w3.eth.chain_id, "sender": acct.address, "block": w3.eth.block_number,
           "chunkBytes": a.chunk, "txs": sent, "totalFeeWei": total_fee,
           "totalFeeEth": total_fee / 1e18, "ethUsd": ETH_USD,
           "usd": total_fee / 1e18 * ETH_USD}
    (ROOT / "out" / ("deploy-" + RELEASE.name + ".json")).write_text(json.dumps(out, indent=2))
    print(f"\nTOTAL {total_fee/1e18:.6f} ETH = ${out['usd']:.2f}  -> out/deploy-rhc.json")


if __name__ == "__main__":
    main()
