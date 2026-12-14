# SPEC — on-chain financial sentiment, v2

Two independently deployable 3-class classifiers. Everything below is what a
reimplementation needs in order to run them from the raw bytes, without the
original training code and without any ML runtime.

## Files

| file | bytes | what it is |
|---|---|---|
| `en-v2-int8.onnx` | 2,056,344 | English weights, dynamic int8 |
| `en-vocab.txt` | 82,584 | 11,925 word-pieces, one per line, line number = token id |
| `zh-v2-int8.onnx` | 824,728 | Chinese weights, dynamic int8 |
| `zh-vocab.txt` | 9,133 | 2,303 tokens (Chinese characters + punctuation) |

Total **2.97 MB**. Hashes in `MANIFEST.json`.

## Model

BERT encoder, 2 layers, hidden 128, 2 heads, FFN 512, GELU, dropout 0.1,
`[CLS]` pooling → linear 128→3.

| | English | Chinese |
|---|---|---|
| params | 2.01 M | 0.77 M |
| vocab | 11,925 | 2,303 |
| embedding share | 76% | 38% |
| base checkpoint | `prajjwal1/bert-tiny` | `uer/chinese_roberta_L-2_H-128` |
| training rows | 9,543 | 1,862 |

## I/O contract

```
input_ids       int64   [batch, 48]
attention_mask  int64   [batch, 48]
-> logits       float32 [batch, 3]   = [negative, neutral, positive]
```

`token_type_ids` is **not** an input — the exported graph does not take it.
Label = `argmax(logits)`.

## Tokenization (must be exact)

BERT WordPiece. From `vocab.txt` only — no `tokenizer.json` needed, no
`sentencepiece`, no runtime tokenizer library:

1. normalize: lowercase, strip accents (NFD, drop Mn), clean control chars
2. whitespace + punctuation split
3. greedy longest-match against `vocab.txt`, continuations prefixed `##`
4. wrap with `[CLS]` (id 2) … `[SEP]` (id 3)
5. truncate to 48 tokens, right-pad with `[PAD]` (id 0), mask 0 on padding

Special ids are the same in both models: `[PAD]=0 [UNK]=1 [CLS]=2 [SEP]=3 [MASK]=4`.

## Accuracy

| model | test set | acc | macro F1 | n |
|---|---|---|---|---|
| en | ticker headlines (`$AAPL - …`) | **0.8157** | 0.7638 | 2,388 |
| zh | financial news titles | **0.7623** | 0.7560 | 467 |

int8 costs nothing measurable: en 0.8157 int8 vs 0.8153 fp32; zh 0.7623 vs 0.7666
(difference is within split noise).

Throughput: ~0.3 ms/headline, single CPU thread.

## Training data and licensing

**English — clean for commercial use.**
`zeroshot/twitter-financial-news-sentiment` (MIT), 9,543 train / 2,388 held-out.
Base `prajjwal1/bert-tiny` (MIT). No non-commercial corpus is used in this build.

The earlier variant also trained on *Financial PhraseBank* and reached 0.867 on
PhraseBank-style sentences, but PhraseBank is **CC BY-NC-SA 3.0** — it was
deliberately dropped. Removing it cost nothing on ticker headlines
(0.8157 vs 0.8166) and cost 13 points on PhraseBank itself (0.737 vs 0.867).

**Chinese — provenance is NOT clean.**
`hw2942/financial-news-sentiment` is derived from CSMAR, a commercial database;
its redistribution/training terms are unstated. Base `uer/chinese_roberta_L-2_H-128`
declares no license. Do not sell access to the zh model until both are replaced
with data you can document.

## Known limits

- 48-token input: headlines and short paragraphs only. No long documents.
- Trained on tweet/news-headline register. Financial statements, analyst prose
  and macros commentary are out of distribution.
- Chinese training set is 2,329 rows total; ±3–4 points of noise on the eval.
- Calibration is poor: a 0.99 does not mean 99% correct, it means the decision
  was easy. Neutral is over-predicted in both models.
- This is sentiment, not a trading signal. No evidence of predictive edge on
  forward returns has been established.

## Runtime options (for whoever rebuilds this)

Shipping `onnxruntime-web` would add ~2 MB of WASM — as large as the models.
A 2-layer/128-hidden encoder is ~150 lines of hand-written JavaScript
(matmul + GELU + layer-norm + softmax + attention over 48 positions), so the
right shape of a self-contained on-chain runner is: weights from calldata,
forward pass written by hand, `vocab.txt` for the tokenizer.
