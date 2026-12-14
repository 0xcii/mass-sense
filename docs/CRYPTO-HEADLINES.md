# Failure log: real crypto headlines

Everything below was run against the deployed models (English model unless marked 中文).
This is the honest answer to "can it read Polymarket / Bitcoin Magazine posts?"

| # | Headline | Prediction | Correct? |
|---|---|---|---|
| 1 | `JUST IN: Bitcoin just completed its first positive weekly close in 10 weeks` | positive 0.95 | ✅ |
| 2 | `JUST IN: Bitcoin Is Suddenly Hurtling Toward A Massive $10.8 Trillion Price 'Game-Changer' - Forbes` | **negative 0.94** | ❌ should be bullish |
| 3 | `JUST IN: Russian fintech company backed by the Kremlin reportedly used Tether to facilitate $10 billion in money laundering.` | **neutral 0.99** | ❌ reads as a negative for the stablecoin narrative |
| 4 | `BlackRock bought nearly 5,000 BTC worth $237.6 million for its spot Bitcoin ETF in 3 days` | positive 0.97 | ✅ |
| 5 | （中文）`🇺🇸 贝莱德过去3天为其现货比特币ETF买入了近5,000枚BTC，价值2.376亿美元` | positive 0.76 | ✅ |
| 6 | `Bitcoin ETF inflows hit record high as institutions pile in` | positive 0.99 | ✅ |
| 7 | `Bitcoin ETF outflows accelerate as risk appetite fades` | **positive 0.97** | ❌ |

Score: 4/7. Two of the three misses are not borderline — they are confidently wrong.

## Why it fails

**1. The label space is "effect on the stock price", not "effect on the narrative".**
The English model learned from financial headlines annotated by investors: does this sentence move a *share price*. Crypto posts move a *narrative*. A $10B laundering story is negative for the industry but has no company whose price it moves — so the model defaults to neutral.

**2. `outflows` / `inflows` are not tied to direction.**
The model keys on the noun (`inflows` → good) and misses the verb phrase semantics when the subject is an ETF, not a company.

**3. Headline rhetoric is out of distribution.**
`JUST IN:`, scare quotes, `👀`, `Hurtling Toward ... 'Game-Changer'`. In the training corpus (financial tweets, 2015–2022), this register barely exists. "Hurtling" appears ~never, and nearby words are negative (`plunge`, `slump`), which drags the prediction.

**4. Emoji and cashtags are stripped or unknown.**
`🇺🇸` and `👀` become `[UNK]`; `$AAPL` style works, `Ƀ` style does not.

## What would fix it

Fine-tune on crypto-native labels. The pipeline in `scripts/train_v2.py` is unchanged; only the corpus differs:

- `TimKoornstra/financial-tweets-sentiment` — 30k+ financial tweets, includes crypto (MIT)
- A few thousand Polymarket / Bitcoin Magazine posts labelled by hand or by a stronger model, then spot-checked
- Keep 48 tokens, int8, and the same on-chain format — re-upload is ~$3.6

Expect 3–5 points of recall on crypto phrasing, and a materially better "outflows" behaviour. Do not expect the $10.8T headline to be fixed by more data alone: it is rhetorical, and a 2M-parameter model will keep struggling with sarcasm and scare quotes.

## How to use it today

Use it on **company-level financial headlines** (`$TICKER`, earnings, downgrades) — that is what it was trained for and it holds 81.6%.

For crypto posts, treat the output as a weak prior and gate it with rules:

```
if /outflow|hack|exploit|laundering|lawsuit|ban/ → force negative
if /inflow|all-time high|approval|upgrade/ → force positive
```

A 40-line rule layer beats a 2M-parameter model on this specific vocabulary, and the pages that use the model should say so.
