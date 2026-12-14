# Mass Sense

**A complete language model, permanently written into a blockchain — and runnable in your browser.**

2.98 MB of weights live in Robinhood Chain calldata. No IPFS, no object storage, no server required to use it. The page pulls the bytes from the chain, verifies the sha256, and runs the forward pass in your tab with ~300 lines of hand-written JavaScript.

![screenshot](docs/screenshot.png)

---

## What the model does

Bilingual financial sentiment classification: **negative / neutral / positive** for headlines up to 48 tokens.

| | English | Chinese |
|---|---|---|
| Parameters | 2.01 M | 0.77 M |
| Vocabulary | 11,925 | 2,303 |
| Architecture | 2 layers / 128 hidden / 2 heads | same |
| Quantization | int8 (dynamic) | int8 |
| Accuracy | **81.57%** (n=2,388) | **76.23%** (n=467) |
| Size | 2.06 MB | 0.82 MB |

Trained from `prajjwal1/bert-tiny` and `uer/chinese_roberta_L-2_H-128` on `zeroshot/twitter-financial-news-sentiment` (MIT) and `hw2942/financial-news-sentiment` respectively. The English build deliberately excludes Financial PhraseBank (CC BY-NC-SA) — dropping it cost 0.09 points on ticker headlines.

## What "on-chain" means here

| Layer | Where |
|---|---|
| Model weights + vocab + spec | Robinhood Chain calldata, 50 transactions |
| The runner itself (`infer.js`, `index.html`) | also on-chain, 2 transactions |
| License / access control | `UsageLicense.sol`, verified on Blockscout |
| **Inference** | **your machine** |

No neural network runs on a blockchain — EVM has no floats, and a single forward pass would cost hundreds of millions of gas. "Fully on-chain" means the artifact is on-chain and anyone can rebuild and run it without permission. That is what this repo does.

## Deployed

| | |
|---|---|
| Chain | Robinhood Chain (4663) |
| License contract | [`0xFCD79e06B877F5A0F098ee5b9d33c9cF5923af0F`](https://robinhoodchain.blockscout.com/address/0xFCD79e06B877F5A0F098ee5b9d33c9cF5923af0F?tab=contract) — source verified |
| Model data | 50 txs, `out/deploy-rhc.json` layout in [`release/v2/MANIFEST.json`](release/v2/MANIFEST.json) |
| Runner (`index.html`, `infer.js`, `config.js`) | 3 txs, [`release/runner/MANIFEST.json`](release/runner/MANIFEST.json) |
| Total cost | **$3.68** |

## Try it

```bash
cd demo && python3 -m http.server 8100
# open http://127.0.0.1:8100  (must be http://, ES modules do not load from file://)
```

First click downloads ~2.9 MB from the RPC (2.7 s), verifies sha256 against the manifest, parses the ONNX, and runs locally. Later calls are ~30 ms.

Hosted API mode is optional and license-gated (see [docs/ACCESS.md](docs/ACCESS.md)); it stays
disabled until you set `MASS_API_BASE` in `demo/config.js`.

## Deploy to Vercel

The demo is a static site — no build step, no backend needed for local inference.

```bash
cd demo && vercel --prod
```

Or import the repo at [vercel.com/new](https://vercel.com/new) with **Root Directory `demo`**,
empty build/install commands, output directory `.`. Full notes in [demo/README.md](demo/README.md).

`infer.js` is an ES module, so it must be served over http(s) — opening `index.html` from the
filesystem will fail.

## Verify it yourself

```bash
pip install web3
python scripts/verify_rhc.py --manifest out/deploy-rhc.json
# OK en-v2-int8.onnx 2,056,344 B
# VERIFIED
```

The script only reads RPC. It rebuilds each file from calldata headers and compares sha256 with the published manifest.

## How the browser runner works

`demo/infer.js` (~300 lines, zero dependencies):

1. minimal protobuf reader extracts the 97 initializers from the ONNX file
2. a graph walk maps anonymous tensors (`val_92_quantized`) to semantic names (`...query.weight`) via their bias
3. dequantize `(int8 − zero_point) × scale` → float32
4. hand-written forward: embeddings → 2 × (attention, LayerNorm, FFN) → pooler → classifier
5. WordPiece tokenizer built from `vocab.txt` (token ids verified identical to HF)

Validated against onnxruntime on 500 held-out headlines: **99.4% argmax agreement**, accuracy 0.834 vs 0.832, max logit delta 0.06 (int8 activation noise).

## Honest limits

- 48-token inputs. Headlines, not documents.
- **Not a trading signal.** No evidence of forward-return edge at this size.
- Crypto-native phrasing is shaky — see [docs/CRYPTO-HEADLINES.md](docs/CRYPTO-HEADLINES.md) for measured failures on real Polymarket / Bitcoin Magazine posts. `"JUST IN: Bitcoin Is Suddenly Hurtling Toward A Massive $10.8 Trillion Price 'Game-Changer'"` comes back **negative 0.94**.
- Chinese model is 5 points weaker than English.

## Writing

- [English long-form](docs/ARTICLE.en.md) — what we built and why
- [中文长文](docs/ARTICLE.md)
- [Launch thread](docs/LAUNCH.md) — 10 posts

## Repo layout

```
contracts/   UsageLicense.sol + deploy script + compiled artifact
demo/        index.html, infer.js (the whole client)
service/     optional FastAPI service for the hosted tier
scripts/     deploy, verify, train, quantize, cost-probe
release/     on-chain manifests and the model SPEC
docs/        deployment record, access model, launch thread, failure log
tests/       local EVM + API tests
```

## 中文简介

一个完整的 2.98 MB 语言模型被永久写进 Robinhood Chain 的 calldata，共 50 笔交易。浏览器从链上拉取权重、校验 sha256，然后在你本地跑完 2 层 BERT 前向——没有服务器、没有 API key。

准确率：英文 81.57%，中文 76.23%。**它不是交易信号**，也不能预测涨跌；对加密圈口语化标题有明显误判，详见 [docs/CRYPTO-HEADLINES.md](docs/CRYPTO-HEADLINES.md)。

## License

Code: MIT. Model weights: MIT-compatible except the Chinese build, whose training data (`hw2942`, derived from CSMAR) has unstated terms — do not resell the Chinese weights until that is replaced.
