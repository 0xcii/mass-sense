# UsageLicense

Single-file, dependency-free ERC-721-ish license bound to a wallet.

- `claim()` — free, one per wallet, gas only
- `activate(tokenId)` — pay `activationFee`, extends `activeUntil` by `period`
- `claimAndActivate()` — one transaction for new users
- `isActive(address)` — what the service reads
- transfers / approvals always revert: this is a right to use, not an asset

Compiled with solc 0.8.26, optimizer 200, evmVersion `cancun`. Verified on
Blockscout at `0xFCD79e06B877F5A0F098ee5b9d33c9cF5923af0F`.
