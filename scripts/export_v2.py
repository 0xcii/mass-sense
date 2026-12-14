"""Export a v2 model to int8 ONNX and report what it would cost as ETH calldata."""
import os, json, time, argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".hf"))

import numpy as np
import torch
from transformers import AutoTokenizer, BertForSequenceClassification
from onnxruntime.quantization import quantize_dynamic, QuantType
import onnxruntime as ort

ETH_USD = 1476.75
GAS_PER_BYTE = 15          # calldata: 16/byte non-zero, 4/byte zero; ~15 for binary

DEMO = {
    "en": ["$AAPL surges after record quarterly earnings beat",
           "Tesla misses delivery estimates, shares slump",
           "Bitcoin ETF inflows hit record high as institutions pile in",
           "Fed holds rates steady, signals patience"],
    "zh": ["央行宣布降准0.5个百分点，释放长期资金约1万亿元",
           "某上市公司因财务造假被立案调查，股价跌停",
           "公司发布公告称将召开年度股东大会"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--maxlen", type=int, default=48)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.src)
    model = BertForSequenceClassification.from_pretrained(a.src).eval()
    ids = tok("the company said it would hold a meeting", return_tensors="pt")
    inp = (torch.ones(1, a.maxlen, dtype=torch.long) * tok.pad_token_id,
           torch.zeros(1, a.maxlen, dtype=torch.long))

    out = ROOT / "out"
    fp32 = out / f"{a.tag}-fp32.onnx"
    int8 = out / f"{a.tag}-int8.onnx"
    torch.onnx.export(model, inp, str(fp32), input_names=["input_ids", "attention_mask"],
                      output_names=["logits"],
                      dynamic_axes={"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"},
                                    "logits": {0: "b"}},
                      opset_version=17)
    size_fp32 = fp32.stat().st_size + sum(p.stat().st_size for p in out.glob(f"{a.tag}-fp32.onnx.data"))
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    mb = int8.stat().st_size / 1e6

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(int8), so, providers=["CPUExecutionProvider"])

    print(f"\n=== {a.tag} ===  fp32 {size_fp32/1e6:.2f} MB -> int8 {mb:.2f} MB")
    for s in DEMO[a.lang]:
        e = tok(s, truncation=True, max_length=a.maxlen, padding="max_length", return_tensors="np")
        t0 = time.time()
        for _ in range(5):
            lg = sess.run(None, {"input_ids": e["input_ids"], "attention_mask": e["attention_mask"]})[0][0]
        ms = (time.time() - t0) / 5 * 1000
        p = np.exp(lg - lg.max()); p /= p.sum()
        print(f"  {['neg','neu','pos'][int(p.argmax())]} {p.max():.2f}  ({ms:.1f} ms)  {s[:60]}")

    gas = mb * 1e6 * GAS_PER_BYTE
    print(f"  calldata gas ~{gas/1e6:.1f}M  ->  @0.1gwei ${gas*0.1e-9*ETH_USD:.2f} | "
          f"@2gwei ${gas*2e-9*ETH_USD:.0f} | @10gwei ${gas*10e-9*ETH_USD:.0f}")
    (out / f"{a.tag}-deploy.json").write_text(json.dumps(
        {"tag": a.tag, "int8_mb": round(mb, 3), "fp32_mb": round(size_fp32 / 1e6, 3),
         "gas": round(gas), "usd_at_0.1gwei": round(gas * 0.1e-9 * ETH_USD, 2)}, indent=2))


if __name__ == "__main__":
    main()
