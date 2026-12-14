"""Local EVM tests for UsageLicense — self-serve claim + paid activation."""
import json, sys
from pathlib import Path

from web3 import Web3
from eth_tester import EthereumTester, PyEVMBackend

ROOT = Path(__file__).resolve().parents[1]
ART = json.loads((ROOT / "contracts" / "UsageLicense.json").read_text())

tester = EthereumTester(backend=PyEVMBackend())
w3 = Web3(Web3.EthereumTesterProvider(tester))
OWNER, USER, TREASURY = w3.eth.accounts[0], w3.eth.accounts[1], w3.eth.accounts[2]
FEE = Web3.to_wei(0.002, "ether")
DAY = 86400

SIGS = ["AlreadyClaimed()", "NotClaimed()", "NotLicenseOwner()",
        "WrongFee(uint256,uint256)", "NotTransferable()", "NotOwner()", "BadPeriod()"]
SEL = {w3.keccak(text=s)[:4].hex(): s.split("(")[0] for s in SIGS}
ok = []


def check(c, label, extra=""):
    ok.append(c)
    print(f"  {'OK  ' if c else 'BAD '} {label}{('  ' + str(extra)) if extra else ''}")


def revert_of(fn):
    import ast
    try:
        fn()
        return None
    except Exception as e:
        msg = str(e)
        i = msg.find("b'" if "b'" in msg else 'b"')
        if i == -1:
            return "revert:empty"
        data = ast.literal_eval(msg[i:].strip())
        return SEL.get(data[:4].hex(), "unknown:" + data[:4].hex())


def main():
    f = w3.eth.contract(abi=ART["abi"], bytecode=ART["bytecode"])
    addr = w3.eth.get_transaction_receipt(f.constructor(
        "Mass AI License", "MASSAI", "https://mass.holly.ink/license/",
        TREASURY, FEE, 30 * DAY).transact({"from": OWNER}))["contractAddress"]
    c = w3.eth.contract(address=addr, abi=ART["abi"])
    print(f"deployed {addr}  {ART['deployedBytes']} B\n")

    c.functions.claim().transact({"from": USER})
    tid, until, active = c.functions.licenseOf(USER).call()
    check(tid == 1 and until == 0 and not active, "claim is free and starts inactive", f"token {tid}")
    check(revert_of(lambda: c.functions.claim().call({"from": USER})) == "AlreadyClaimed",
          "one license per wallet")

    check(revert_of(lambda: c.functions.activate(1).call({"from": USER, "value": FEE - 1})) == "WrongFee",
          "underpaying activation rejected")
    check(revert_of(lambda: c.functions.activate(999).call({"from": USER, "value": FEE})) == "NotLicenseOwner",
          "cannot activate someone else's license")

    now = w3.eth.get_block("latest")["timestamp"]
    c.functions.activate(1).transact({"from": USER, "value": FEE})
    tid, until, active = c.functions.licenseOf(USER).call()
    check(active and abs(until - (now + 30 * DAY)) <= 5, "activation buys 30 days",
          f"until +{(until - now)//DAY}d")

    c.functions.activate(1).transact({"from": USER, "value": FEE})
    _, until2, _ = c.functions.licenseOf(USER).call()
    check(until2 == until + 30 * DAY, "early renewal extends, does not reset",
          f"+{(until2 - until)//DAY}d")

    # eth-tester >=0.13 takes an absolute timestamp, not an offset
    tester.time_travel(w3.eth.get_block("latest")["timestamp"] + 61 * DAY)
    tester.mine_blocks(1)
    active_now, until_now = c.functions.isActive(USER).call()
    check(not active_now, "license expires on its own", f"now > until by {(w3.eth.get_block('latest')['timestamp']-until_now)//DAY}d")

    tx = c.functions.claimAndActivate().transact({"from": TREASURY, "value": FEE})
    rc = w3.eth.wait_for_transaction_receipt(tx)
    tid3, _, act3 = c.functions.licenseOf(TREASURY).call()
    check(rc["status"] == 1 and tid3 == 2 and act3, "claimAndActivate is one click for new users",
          f"gas {rc['gasUsed']:,}")

    check(revert_of(lambda: c.functions.transferFrom(USER, TREASURY, 1).call({"from": USER})) == "NotTransferable",
          "license is bound to the wallet")
    check(revert_of(lambda: c.functions.approve(TREASURY, 1).call({"from": USER})) == "NotTransferable",
          "no approvals either")
    check(revert_of(lambda: c.functions.setFee(1, 1).call({"from": USER})) == "NotOwner",
          "fee changes are owner-only")

    before = w3.eth.get_balance(TREASURY)
    c.functions.withdraw().transact({"from": OWNER})
    gained = Web3.from_wei(w3.eth.get_balance(TREASURY) - before, "ether")
    check(float(gained) >= 0.006, "withdraw sweeps fees to treasury", f"{gained} ETH")

    print(f"\n{sum(ok)}/{len(ok)} checks passed")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
