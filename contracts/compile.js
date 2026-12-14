const fs = require("fs"), solc = require("solc");
const src = fs.readFileSync("UsageLicense.sol", "utf8");
const input = {
  language: "Solidity",
  sources: { "UsageLicense.sol": { content: src } },
  settings: {
    optimizer: { enabled: true, runs: 200 },
    outputSelection: { "*": { "*": ["abi", "evm.bytecode.object", "evm.deployedBytecode.object"] } },
  },
};
const out = JSON.parse(solc.compile(JSON.stringify(input)));
let bad = false;
for (const e of out.errors || []) {
  if (e.severity === "error") { console.error(e.formattedMessage); bad = true; }
  else console.warn(e.formattedMessage.split("\n")[0]);
}
if (bad) process.exit(1);
const c = out.contracts["UsageLicense.sol"]["UsageLicense"];
fs.writeFileSync("UsageLicense.json", JSON.stringify({
  abi: c.abi,
  bytecode: "0x" + c.evm.bytecode.object,
  deployedBytes: c.evm.deployedBytecode.object.length / 2,
}, null, 2));
console.log("compiled: bytecode", c.evm.bytecode.object.length / 2, "bytes | deployed", c.evm.deployedBytecode.object.length / 2, "bytes");
