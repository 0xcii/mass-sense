"""Deploy UsageLicense to Robinhood Chain.

  python contracts/deploy_license.py --dry-run
  PRIVATE_KEY=0x... python contracts/deploy_license.py
"""
import os, json, argparse
from pathlib import Path

from web3 import Web3
from eth_account import Account

ROOT = Path(__file__).resolve().parents[1]
ART = json.loads((ROOT / "contracts" / "UsageLicense.json").read_text())
RPC = os.environ.get("RPC", "https://rpc.mainnet.chain.robinhood.com")
ETH_USD = float(os.environ.get("ETH_USD", "1476.75"))
NAME, SYMBOL = "Mass AI License", "MASSAI"
BASE_URI = "https://mass.holly.ink/license/"
FEE_ETH = 0.002          # ~$3 per 30 days
PERIOD_DAYS = 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--treasury", default=os.environ.get("TREASURY"))
    ap.add_argument("--fee-eth", type=float, default=FEE_ETH)
    ap.add_argument("--period-days", type=int, default=PERIOD_DAYS)
    a = ap.parse_args()

    fee = int(a.fee_eth * 1e18)
    period = a.period_days * 86400
    w3 = Web3(Web3.HTTPProvider(RPC, request_kwargs={"timeout": 60}))
    gp = w3.eth.gas_price
    print(f"chain {w3.eth.chain_id}  gasPrice {gp/1e9:.4f} gwei  ETH ${ETH_USD}")
    print(f"fee {a.fee_eth} ETH (${a.fee_eth*ETH_USD:.2f}) / {a.period_days} days")

    if a.dry_run:
        dummy = "0x" + "11" * 20
        f = w3.eth.contract(abi=ART["abi"], bytecode=ART["bytecode"])
        tx = f.constructor(NAME, SYMBOL, BASE_URI, dummy, fee, period).build_transaction(
            {"from": dummy, "nonce": 0, "gasPrice": int(gp * 3)})
        gas = w3.eth.estimate_gas({k: v for k, v in tx.items() if k != "gas"})
        eth = gas * gp / 1e18
        print(f"deploy {gas:,} gas = {eth:.6f} ETH = ${eth*ETH_USD:.3f}")
        claim_gas = 103_000   # measured: claimAndActivate in tests
        print(f"user claim+activate ~{claim_gas:,} gas = ${claim_gas*gp/1e18*ETH_USD:.4f} (user pays)")
        return

    key = os.environ.get("PRIVATE_KEY")
    if not key:
        raise SystemExit("PRIVATE_KEY not set")
    acct = Account.from_key(key)
    treasury = a.treasury or acct.address
    print(f"deployer {acct.address}  balance {w3.eth.get_balance(acct.address)/1e18:.6f} ETH")

    f = w3.eth.contract(abi=ART["abi"], bytecode=ART["bytecode"])
    tx = f.constructor(NAME, SYMBOL, BASE_URI, Web3.to_checksum_address(treasury), fee, period)
    tx = tx.build_transaction({"from": acct.address,
                               "nonce": w3.eth.get_transaction_count(acct.address),
                               "gas": 1_500_000, "maxFeePerGas": int(gp * 3),
                               "maxPriorityFeePerGas": 0, "chainId": w3.eth.chain_id})
    h = w3.eth.send_raw_transaction(acct.sign_transaction(tx).raw_transaction)
    rc = w3.eth.wait_for_transaction_receipt(h, timeout=180)
    addr = rc["contractAddress"]
    fee_paid = rc["gasUsed"] * (rc.get("effectiveGasPrice") or gp)
    print(f"UsageLicense at {addr}  tx {h.hex()}")
    print(f"deploy gas {rc['gasUsed']:,}  fee {fee_paid/1e18:.6f} ETH = ${fee_paid/1e18*ETH_USD:.4f}")

    out = {"chainId": w3.eth.chain_id, "contract": addr, "treasury": treasury,
           "activationFeeWei": fee, "periodSeconds": period, "deployTx": h.hex(),
           "explorer": f"https://robinhoodchain.blockscout.com/address/{addr}"}
    (ROOT / "out" / "license-deploy.json").write_text(json.dumps(out, indent=2))
    print(f"saved out/license-deploy.json\n{out['explorer']}")



if __name__ == "__main__":
    main()
