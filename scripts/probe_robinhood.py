"""Measure what it actually costs to carry N bytes of calldata on Robinhood Chain.

Uses the live public RPC, no funds and no private key:
  * eth_estimateGas  -> L2 execution gas for a plain self-transfer carrying the data
  * NodeInterface    -> the L1 poster (data availability) component in gas units
  * receipt gas price base fee -> ETH
"""
import json, os, random, sys
from web3 import Web3

RPC = os.environ.get("RPC", "https://rpc.mainnet.chain.robinhood.com")
w3 = Web3(Web3.HTTPProvider(RPC, request_kwargs={"timeout": 30}))
NODE_IFACE = "0x00000000000000000000000000000000000000C8"
ETH_USD = float(os.environ.get("ETH_USD", "1476.75"))

NODE_ABI = [{
    "inputs": [{"internalType": "address", "name": "to", "type": "address"},
               {"internalType": "bool", "name": "contractCreation", "type": "bool"},
               {"internalType": "bytes", "name": "data", "type": "bytes"}],
    "name": "gasEstimateComponents",
    "outputs": [{"internalType": "uint64", "name": "gasEstimate", "type": "uint64"},
                {"internalType": "uint64", "name": "gasEstimateForL1", "type": "uint64"},
                {"internalType": "uint256", "name": "baseFee", "type": "uint256"},
                {"internalType": "uint256", "name": "l1BaseFeeEstimate", "type": "uint256"}],
    "stateMutability": "view", "type": "function"}]
node = w3.eth.contract(address=Web3.to_checksum_address(NODE_IFACE), abi=NODE_ABI)

SENDER = "0x0000000000000000000000000000000000000001"
SELF = "0x1111111111111111111111111111111111111111"


def payload(nbytes, seed=0):
    rnd = random.Random(seed)
    return bytes(rnd.getrandbits(8) for _ in range(nbytes))


def probe(nbytes):
    data = "0x" + payload(nbytes).hex()
    gas_l2 = w3.eth.estimate_gas({"from": SENDER, "to": SELF, "value": 0, "data": data})
    comp = node.functions.gasEstimateComponents(SELF, False, bytes.fromhex(data[2:])).call(
        {"from": SENDER})
    total_gas, l1_gas, base_fee, l1_base = comp
    return {"bytes": nbytes, "l2_gas": gas_l2, "total_gas": total_gas,
            "l1_gas": l1_gas, "base_fee_wei": base_fee, "l1_base_wei": l1_base}


def main():
    print(f"chain {w3.eth.chain_id}  block {w3.eth.block_number}")
    gas_price = w3.eth.gas_price
    print(f"gasPrice {gas_price} wei = {gas_price/1e9:.4f} gwei   ETH ${ETH_USD}\n")

    sizes = [256, 4096, 32768, 131072, 524288]
    rows = []
    print(f"{'bytes':>8} {'L2 gas':>12} {'total gas':>12} {'L1 gas':>10} {'gas/byte':>9} {'USD/1MB':>9}")
    for n in sizes:
        try:
            r = probe(n)
        except Exception as e:
            print(f"{n:>8} FAILED: {str(e)[:90]}")
            continue
        r["usd"] = r["total_gas"] * gas_price / 1e18 * ETH_USD
        r["usd_per_mb"] = r["usd"] / (n / 1e6)
        rows.append(r)
        print(f"{n:>8} {r['l2_gas']:>12,} {r['total_gas']:>12,} {r['l1_gas']:>10,} "
              f"{r['total_gas']/n:>9.2f} {'$'+format(r['usd_per_mb'], '.2f'):>9}")

    if rows:
        big = rows[-1]
        per_byte = big["total_gas"] / big["bytes"]
        print(f"\nlinear model: {per_byte:.2f} gas/byte  "
              f"({per_byte*1e6/1e6:.1f}M gas per MB, ${per_byte*1e6*gas_price/1e18*ETH_USD:.2f}/MB)")
        for mb in (0.82, 2.06, 2.97):
            gas = mb * 1e6 * per_byte
            print(f"  {mb:4.2f} MB -> {gas/1e6:6.1f}M gas -> {gas*gas_price/1e18:.6f} ETH "
                  f"= ${gas*gas_price/1e18*ETH_USD:.2f}")
    json.dump(rows, open("out/rhc-probe.json", "w"), indent=2)


if __name__ == "__main__":
    main()
