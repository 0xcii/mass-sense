"""v2: one tiny 3-class sentiment model per language.

English : twitter-financial-news ($TICKER headlines, 9.5k train / 2.4k test)
          + Financial PhraseBank (in-domain sentences)
Chinese : hw2942/financial-news-sentiment (2,329 news titles)

Both start from a 2-layer/128-hidden BERT, then get their vocab pruned to the
word-pieces/chars that actually occur, then int8-quantized for calldata.
"""
import os, csv, json, random, time, argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".hf"))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoTokenizer, PreTrainedTokenizerFast, BertConfig,
                          BertForSequenceClassification, AutoConfig)
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import BertPreTokenizer
from tokenizers.normalizers import BertNormalizer
from tokenizers.processors import BertProcessing
from huggingface_hub import hf_hub_download

LABELS = ["negative", "neutral", "positive"]
SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
MAXLEN = {"en": 48, "zh": 48}


# ---------------------------------------------------------------- data
def load_en():
    def rows_of(path):
        out = []
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                # dataset card: 0=Bearish 1=Bullish 2=Neutral
                out.append((r["text"].strip(), {0: 0, 1: 2, 2: 1}[int(r["label"])]))
        return out

    import zipfile
    z = zipfile.ZipFile(ROOT / "data" / "FinancialPhraseBank-v1.0.zip")
    name = [x for x in z.namelist() if "75Agree.txt" in x][0]
    pb = []
    for line in z.read(name).decode("latin-1").splitlines():
        if line.strip():
            s, l = line.strip().rsplit("@", 1)
            pb.append((s.strip(), {"negative": 0, "neutral": 1, "positive": 2}[l.strip().lower()]))

    rng = random.Random(42)
    rng.shuffle(pb)
    n = len(pb)
    pb_tr, pb_va, pb_te = pb[:int(.8 * n)], pb[int(.8 * n):int(.9 * n)], pb[int(.9 * n):]
    if os.environ.get("NO_PB") == "1":
        # PhraseBank is CC BY-NC-SA: a commercial build cannot use it.
        return rows_of(ROOT / "data" / "sent_train.csv"), pb_va, {"ticker": rows_of(ROOT / "data" / "sent_valid.csv"), "phrasebank": pb_te}
    tw_tr = rows_of(ROOT / "data" / "sent_train.csv")
    tw_te = rows_of(ROOT / "data" / "sent_valid.csv")
    return tw_tr + pb_tr, pb_va, {"ticker": tw_te, "phrasebank": pb_te}


def load_zh():
    rows = []
    with open(ROOT / "data" / "zh_train2.csv", newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append((r["Title"].strip(), int(r["labels"])))  # 0=neg 1=neu 2=pos
    rng = random.Random(42)
    by = {0: [], 1: [], 2: []}
    for r in rows:
        by[r[1]].append(r)
    tr, te = [], []
    for l, items in by.items():
        rng.shuffle(items)
        k = int(.8 * len(items))
        tr += items[:k]; te += items[k:]
    rng.shuffle(tr); rng.shuffle(te)
    return tr, te, {"zh": te}


# ---------------------------------------------------------------- tok
def build_tok(vocab_list, max_len):
    wv = {t: i for i, t in enumerate(vocab_list)}
    tk = Tokenizer(WordPiece(vocab=wv, unk_token="[UNK]"))
    tk.normalizer = BertNormalizer(lowercase=True, strip_accents=True)
    tk.pre_tokenizer = BertPreTokenizer()
    tk.post_processor = BertProcessing(("[SEP]", wv["[SEP]"]), ("[CLS]", wv["[CLS]"]))
    return PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]",
                                   cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]",
                                   model_max_length=max_len)


class DS(Dataset):
    def __init__(self, rows, tok, max_len):
        self.enc = tok([r[0] for r in rows], truncation=True, max_length=max_len,
                       padding="max_length", return_tensors="pt")
        self.y = torch.tensor([r[1] for r in rows], dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.enc["input_ids"][i], self.enc["attention_mask"][i], self.y[i]


@torch.no_grad()
def evaluate(model, rows, tok, device, max_len, tag=""):
    model.eval()
    dl = DataLoader(DS(rows, tok, max_len), batch_size=128)
    preds, gold = [], []
    for ids, mask, y in dl:
        preds.append(model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits.argmax(-1).cpu())
        gold.append(y)
    p, g = torch.cat(preds).numpy(), torch.cat(gold).numpy()
    acc = float((p == g).mean())
    f1s = []
    for c in range(3):
        tp = int(((p == c) & (g == c)).sum()); fp = int(((p == c) & (g != c)).sum())
        fn = int(((p != c) & (g == c)).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    if tag:
        print(f"    {tag:12s} n={len(g):5d}  acc={acc:.4f}  macro_f1={float(np.mean(f1s)):.4f}  "
              f"pred={np.bincount(p, minlength=3).tolist()}")
    return acc, float(np.mean(f1s))


def fit(model, tr, tok, device, max_len, epochs, lr, tag):
    dl = DataLoader(DS(tr, tok, max_len), batch_size=32, shuffle=True)
    cnt = np.bincount([r[1] for r in tr], minlength=3).astype(np.float32)
    w = torch.tensor(cnt.sum() / (3 * cnt), dtype=torch.float32).to(device)
    lossf = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = len(dl) * epochs; warm = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    t0 = time.time()
    for ep in range(epochs):
        model.train(); run = 0.0
        for ids, mask, y in dl:
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            loss = lossf(model(input_ids=ids, attention_mask=mask).logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            run += loss.item()
        print(f"    [{tag}] epoch {ep+1}/{epochs} loss={run/len(dl):.4f} ({time.time()-t0:.0f}s)")


def prune(model_path, tr, base_tok, device, max_len, epochs, lr, outdir, param_share_hint=""):
    """Rebuild the embedding table around the vocabulary the training data uses."""
    old = BertForSequenceClassification.from_pretrained(model_path).eval()
    enc = base_tok([r[0] for r in tr], truncation=True, max_length=max_len, padding=False)
    used = set()
    for ids in enc["input_ids"]:
        used.update(ids)
    keep = sorted(i for i in used if i >= 5)
    vocab = SPECIALS + [base_tok.convert_ids_to_tokens(i) for i in keep]
    tok = build_tok(vocab, max_len)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "vocab.txt").write_text("\n".join(vocab) + "\n")

    cfg = BertConfig(vocab_size=len(vocab), hidden_size=128, num_hidden_layers=2,
                     num_attention_heads=2, intermediate_size=512,
                     max_position_embeddings=512, type_vocab_size=2,
                     hidden_act="gelu", num_labels=3)
    new = BertForSequenceClassification(cfg)
    sd = old.state_dict()
    W = sd["bert.embeddings.word_embeddings.weight"]
    Wn = torch.zeros(len(vocab), W.shape[1])
    Wn[0:5] = W[[0, 100, 101, 102, 103]]
    Wn[5:] = W[keep]
    sd["bert.embeddings.word_embeddings.weight"] = Wn
    new.load_state_dict(sd); new = new.to(device)
    print(f"    vocab {len(base_tok)} -> {len(vocab)}   params "
          f"{sum(p.numel() for p in old.parameters())/1e6:.2f}M -> "
          f"{sum(p.numel() for p in new.parameters())/1e6:.2f}M")
    fit(new, tr, tok, device, max_len, epochs, lr, "pruned")
    new.save_pretrained(outdir); tok.save_pretrained(outdir)
    return outdir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "zh"], required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--prune-epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    a = ap.parse_args()
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    ml = MAXLEN[a.lang]

    if a.lang == "en":
        tr, va, tests = load_en()
        base_tok = AutoTokenizer.from_pretrained("bert-base-uncased")
        cfg = BertConfig(vocab_size=30522, hidden_size=128, num_hidden_layers=2,
                         num_attention_heads=2, intermediate_size=512,
                         max_position_embeddings=512, type_vocab_size=2,
                         hidden_act="gelu", num_labels=3)
        model = BertForSequenceClassification(cfg)
        sd = torch.load(hf_hub_download("prajjwal1/bert-tiny", "pytorch_model.bin"),
                        map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=False)
        nn.init.normal_(model.classifier.weight, std=0.02); nn.init.zeros_(model.classifier.bias)
        model = model.to(device)
        out = ROOT / "out" / "en-v2"
    else:
        tr, va, tests = load_zh()
        base_tok = AutoTokenizer.from_pretrained("uer/chinese_roberta_L-2_H-128")
        model = BertForSequenceClassification.from_pretrained(
            "uer/chinese_roberta_L-2_H-128", num_labels=3, ignore_mismatched_sizes=True).to(device)
        for p_ in model.parameters():
            p_.requires_grad_(True)
        out = ROOT / "out" / "zh-v2"

    print(f"=== {a.lang}  device={device}  train={len(tr)} val={len(va)} ===")
    print(f"    base params {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    fit(model, tr, base_tok, device, ml, a.epochs, a.lr, "base")
    base_metrics = {}
    base_metrics["val"] = evaluate(model, va, base_tok, device, ml, "base/val")
    for k, rows in tests.items():
        base_metrics[k] = evaluate(model, rows, base_tok, device, ml, f"base/{k}")
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out); base_tok.save_pretrained(out)

    print("  -- pruning vocabulary --")
    pdir = prune(out, tr, base_tok, device, ml, a.prune_epochs, a.lr, ROOT / "out" / f"{a.lang}-v2-pruned")
    ptok = AutoTokenizer.from_pretrained(pdir)
    pmodel = BertForSequenceClassification.from_pretrained(pdir).to(device)
    pruned_metrics = {"val": evaluate(pmodel, va, ptok, device, ml, "pruned/val")}
    for k, rows in tests.items():
        pruned_metrics[k] = evaluate(pmodel, rows, ptok, device, ml, f"pruned/{k}")

    (ROOT / "out" / f"v2-{a.lang}-report.json").write_text(json.dumps(
        {"lang": a.lang, "train_n": len(tr), "base": base_metrics, "pruned": pruned_metrics}, indent=2))


if __name__ == "__main__":
    main()
