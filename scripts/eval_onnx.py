"""Evaluate the exported int8 ONNX artifacts — the thing that actually goes on-chain."""
import os, csv, random, json, argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".hf"))

import numpy as np
from transformers import AutoTokenizer
import onnxruntime as ort

NA = ["negative", "neutral", "positive"]


def read_csv(path, text_col, conv):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append((r[text_col].strip(), conv(r)))
    return rows


def phrasebank_test():
    import zipfile
    z = zipfile.ZipFile(ROOT / "data" / "FinancialPhraseBank-v1.0.zip")
    name = [x for x in z.namelist() if "75Agree.txt" in x][0]
    rows = []
    for line in z.read(name).decode("latin-1").splitlines():
        if line.strip():
            s, l = line.strip().rsplit("@", 1)
            rows.append((s.strip(), {"negative": 0, "neutral": 1, "positive": 2}[l.strip().lower()]))
    random.Random(42).shuffle(rows)
    return rows[int(0.9 * len(rows)):]


def metrics(p, g, tag):
    acc = float((p == g).mean())
    f1s = []
    for c in range(3):
        tp = int(((p == c) & (g == c)).sum()); fp = int(((p == c) & (g != c)).sum())
        fn = int(((p != c) & (g == c)).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    print(f"  {tag:14s} n={len(g):5d}  acc={acc:.4f}  macro_f1={float(np.mean(f1s)):.4f}  "
          f"gold={np.bincount(g, minlength=3).tolist()} pred={np.bincount(p, minlength=3).tolist()}")
    return acc, float(np.mean(f1s))


def run(model_dir, onnx_path, rows, maxlen=48):
    tok = AutoTokenizer.from_pretrained(model_dir)
    so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    preds = []
    for i in range(0, len(rows), 256):
        batch = rows[i:i + 256]
        e = tok([r[0] for r in batch], truncation=True, max_length=maxlen,
                padding="max_length", return_tensors="np")
        lg = s.run(None, {"input_ids": e["input_ids"], "attention_mask": e["attention_mask"]})[0]
        preds += lg.argmax(-1).tolist()
    return np.array(preds), np.array([r[1] for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "zh"], required=True)
    a = ap.parse_args()
    res = {}
    if a.lang == "en":
        tw = read_csv(ROOT / "data" / "sent_valid.csv", "text",
                      lambda r: {0: 0, 1: 2, 2: 1}[int(r["label"])])
        res["ticker"] = metrics(*run(ROOT / "out" / "en-v2-pruned", ROOT / "out" / "en-v2-int8.onnx", tw), "ticker int8")
        res["phrasebank"] = metrics(*run(ROOT / "out" / "en-v2-pruned", ROOT / "out" / "en-v2-int8.onnx",
                                         phrasebank_test()), "phrasebank int8")
    else:
        # must reuse the exact held-out split from training, otherwise training
        # rows leak into the eval set and the number is meaningless
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from train_v2 import load_zh
        _, held_out, _ = load_zh()
        res["zh"] = metrics(*run(ROOT / "out" / "zh-v2-pruned", ROOT / "out" / "zh-v2-int8.onnx",
                                 held_out), "zh int8")
    (ROOT / "out" / f"eval-int8-{a.lang}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
