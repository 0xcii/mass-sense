# We wrote a language model into a blockchain, then made it run in your browser

## I

Start with a question.

If GitHub took down an open model tomorrow — if a Hugging Face repo disappeared, if a company's API went dark — would that model still exist?

Most answers begin with "redundant backups." But backup depends on a premise: that the host keeps hosting. More copies, more dependencies.

We wanted a harder question: **can a model exist without depending on anyone's willingness to keep it?**

That isn't rhetoric. It has a measurable answer: write every byte to a blockchain and see whether it is still there.

## II

Three numbers.

**2.98 MB** — everything we put on-chain.

**81.57%** — accuracy of the English model on 2,388 held-out headlines.

**$3.68** — the total cost of making it permanent, including the contract and the runner itself.

Together they make the whole argument: permanent hosting for a model now costs about as much as lunch.

## III

This is not a general assistant.

It does one thing: given a financial headline, decide whether it reads negative, neutral, or positive for the share price. Input cap is 48 tokens.

Why so narrow? Because at this size, only narrow works. A 2-million-parameter model cannot hold a conversation, write code, or reason in steps. What it can do is be right about one thing inside a narrow distribution.

Two builds:

| | English | Chinese |
|---|---|---|
| Parameters | 2.01 M | 0.77 M |
| Vocabulary | 11,925 | 2,303 |
| Accuracy | 81.57% | 76.23% |
| After quantization | 2.06 MB | 0.82 MB |

Both start from tiny BERTs — 2 layers, 128 hidden.

What actually shrank them wasn't quantization. It was **vocabulary pruning**. The embedding table was 89% of the parameters: of 30,522 word-pieces, the training corpus used 11,925. Delete the rest, remap the weights, fine-tune once more. Parameters fell from 4.39 M to 2.01 M and accuracy went *up* 1.2 points.

Then int8, dynamic, per-tensor. That step cost nothing measurable: 88.15% in, 88.15% out.

One decision deserves its own paragraph. The English build **walks away from Financial PhraseBank** — the standard dataset for this task, good for a couple of points. Its license is CC BY-NC-SA: non-commercial. Dropping it cost 0.09 points on ticker-style headlines.

We kept the option to sell the thing instead of the 0.09.

## IV

Putting it on-chain was tedious, not clever.

Not "upload the file" — one transaction per chunk. Each transaction's calldata carries a block of bytes prefixed with an 8-byte header: `RHM1`, file id, chunk index, chunk count.

The first attempt used 512 KB chunks. Every one was rejected with `oversized data` — this chain's sequencer refuses roughly anything above 96 KB of calldata per transaction.

So we re-cut at 64 KB, 50 transactions:

```
SPEC.md            1 tx     4,024 B
en-v2-int8.onnx   33 txs 2,056,344 B
en-vocab.txt       2 txs    82,584 B
zh-v2-int8.onnx   13 txs   824,728 B
zh-vocab.txt       1 tx      9,133 B
```

About 120 M gas. At 0.02 gwei: **$3.57**.

No contract, no IPFS, no Arweave. The blocks are the repository.

Three more transactions later, the runner and the page itself went up too. The whole executable stack now lives on-chain: weights, vocabulary, spec, inference code, page.

## V

How do you know it's real?

Anyone can rebuild those files from the chain, reading nothing but RPC.

The repo ships a script that touches no local copy. It pulls calldata, concatenates by header index, hashes, compares against the published manifest:

```
OK   en-v2-int8.onnx    2,056,344 B   e60b7075…
OK   en-vocab.txt          82,584 B   ec6ff012…
OK   zh-v2-int8.onnx      824,728 B   de5442e1…
OK   zh-vocab.txt           9,133 B   2588aca4…
VERIFIED
```

That output isn't "trust us." It's "run it yourself."

## VI

Half the story was still missing.

A model on-chain is not a model that runs. If you need a website and a server to use it, "permanent" is only half true — servers get switched off.

So the last piece: **let the browser do the inference.**

The hard part isn't compute. It's that the model file is ONNX, a protobuf graph. Normally you'd pull in onnxruntime — a 2 MB WASM runtime.

We took the dumber road. We wrote it by hand.

Three hundred lines of JavaScript, zero dependencies:

1. a minimal protobuf reader that pulls 97 weight tensors out of the ONNX file
2. a graph walk that maps anonymous tensors (`val_92_quantized`) to semantic names (`...query.weight`) via the bias they feed — not by guessing an order
3. dequantization: `(int8 − zero_point) × scale` → float32
4. a hand-written two-layer BERT forward pass: embeddings, attention, LayerNorm, FFN, pooler, classifier
5. a WordPiece tokenizer aligned with Hugging Face down to the token id

Correctness isn't a claim. We checked it against onnxruntime on 500 held-out headlines:

- **99.4%** argmax agreement
- accuracy 0.834 vs 0.832
- max logit delta 0.06

The gap is int8 activation quantization — exactly the noise you'd expect at this size.

In practice: open the page, pull 35 transactions (~2.9 MB) over RPC, verify sha256, parse, compute. **2.7 s cold, 30 ms per headline.** A warm batch of three runs in 58 ms.

No server. No API key. No account.

## VII

Then we deployed a usage contract.

And here is the distinction we kept repeating: **a token cannot gate a model.**

The weights are public. Anyone can download them, copy them, run them. Any design where "you must pay to use the model" is a design that a twenty-line script defeats.

What you can sell is service: hosted inference, batch endpoints, uptime.

The contract does very little. `claim()` gives you a license, free, one per wallet. `activate()` costs 0.002 ETH for 30 days and 1,000 calls. The license is bound to the wallet — `transferFrom` reverts. It is a right to use, not an asset.

It expires. That is not a flaw, that is the design. Time-based pricing is the only coherent model for a hosted service.

By the same logic, inference in the browser **does not check the license**. Anyone who opens the page can use it, forever.

## VIII

Now the part it gets wrong.

81.57% sounds fine, but that number is for company-level financial headlines. Point it at crypto Twitter and it is confidently wrong.

We ran real posts through it:

| Headline | Prediction | Correct? |
|---|---|---|
| `JUST IN: Bitcoin just completed its first positive weekly close in 10 weeks` | positive 0.95 | ✅ |
| `JUST IN: Bitcoin Is Suddenly Hurtling Toward A Massive $10.8 Trillion Price 'Game-Changer'` | negative 0.94 | ❌ |
| `JUST IN: Russian fintech…Tether…$10 billion money laundering` | neutral 0.99 | ❌ |
| `Bitcoin ETF inflows hit record high` | positive 0.99 | ✅ |
| `Bitcoin ETF outflows accelerate` | positive 0.97 | ❌ |

Three wrong out of five, and two of them aren't close calls. They are confidently wrong.

The reason isn't mysterious. Its label space is "effect on a share price," not "effect on a narrative." `outflows` is still just a finance noun to it. `JUST IN:`, scare quotes, emoji — that register barely exists in the training data.

It's in the repo as a failure log, not buried.

That lesson may be worth more than the model: **a 2-million-parameter model is reliable inside a narrow distribution, and once you leave it, it is wrong with exactly the same confidence.** Knowing where the edge is matters more than the accuracy number.

## IX

Finally, why care.

Not because 81.57% is impressive. It isn't.

Because "permanent" just became cheap enough for an individual.

Until now, keeping a model available meant a server, a domain, maintenance, a recurring bill, and a person willing to keep doing it.

Now a 3 MB model, for 3.68 dollars, gets a lifetime as long as the chain. No foundation, no donations, no one who has to remember it exists.

That number did not exist before. Now it does.

If the pattern holds, the next question isn't "will the model be deleted" but "why isn't everything else up there yet."

The cost is worth stating too: once on-chain, it cannot be changed. Wrong is wrong, forever. You should only write a version you're sure deserves to persist.

## X

If you want to check whether any of this is true:

- repo: `github.com/0xcii/mass-sense`
- contract: `0xFCD79e06B877F5A0F098ee5b9d33c9cF5923af0F` — source verified on the explorer
- page: open it. Local inference, no permission needed.

Start with the verify script. If it prints `VERIFIED`, you can believe half of what this article claims.

For the other half, open the page and watch it compute with nothing but an RPC endpoint behind it.

It will.

---

*Sentiment classification is not investment advice. The model gets things wrong, especially on phrasings it never saw. Trade at your own risk.*
