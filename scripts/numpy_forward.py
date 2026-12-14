"""Dequantize the int8 ONNX and reimplement the forward pass in plain numpy.

This is the reference implementation the browser runner is checked against: if
a float32 forward with dequantized weights reproduces the quantized graph, then
a ~300-line JS runner can too — with no ONNX runtime at all.
"""
import sys, json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "out" / "en-v2-int8.onnx"
TOK = ROOT / "out" / "en-v2-pruned"


def load_params(path):
    m = onnx.load(str(path))
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}

    # map each quantized weight to its bias by walking MatMulInteger -> Add(bias)
    producer = {}          # tensor name -> node that produced it
    for n in m.graph.node:
        for o in n.output:
            producer[o] = n

    consumers = {}
    for n in m.graph.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)

    def find_bias(start, depth=8):
        """Walk forward from a MatMulInteger output until an Add pairs a .bias."""
        frontier, seen = [start], set()
        for _ in range(depth):
            nxt = []
            for t in frontier:
                for c in consumers.get(t, []):
                    if c.op_type == "Add":
                        for i in c.input:
                            if i.endswith(".bias") and i in inits:
                                return i[: -len(".bias")]
                    for o in c.output:
                        if o not in seen:
                            seen.add(o); nxt.append(o)
            frontier = nxt
        return None

    quant_to_name = {}
    for n in m.graph.node:
        if n.op_type not in ("MatMulInteger", "MatMul"):
            continue
        b = n.input[1]
        if b not in inits:
            continue
        bias = find_bias(n.output[0])
        if bias:
            quant_to_name[b] = bias

    P = {}
    for name, arr in inits.items():
        if name.endswith("_quantized"):
            base = name[: -len("_quantized")]           # e.g. val_92 / word_embeddings.weight
            scale = np.asarray(inits[base + "_scale"]).reshape(())
            zp = np.asarray(inits[base + "_zero_point"]).reshape(())
            w = (arr.astype(np.float32) - float(zp)) * float(scale)
            target = (quant_to_name[name] + ".weight") if name in quant_to_name \
                else base.replace(".weight_Transposed", ".weight")
            P[target] = w
            continue
        if name.endswith("_scale") or name.endswith("_zero_point"):
            continue
        if name.startswith("val_") or name in ("new_ones", "expand", "bert.embeddings.position_ids"):
            continue
        P[name] = arr.astype(np.float32) if arr.dtype != np.float32 else arr
    return P


def layernorm(x, w, b, eps=1e-12):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def forward(P, ids, mask, n_layers=2, n_heads=2):
    L = int(np.max(ids)) if ids.size else 0
    seq = ids.shape[1]
    W = P["bert.embeddings.word_embeddings.weight"]
    x = W[ids] + P["bert.embeddings.position_embeddings.weight"][:seq][None, :, :] \
        + P["bert.embeddings.token_type_embeddings.weight"][0][None, None, :]
    x = layernorm(x, P["bert.embeddings.LayerNorm.weight"], P["bert.embeddings.LayerNorm.bias"])

    d = x.shape[-1]
    hd = d // n_heads
    # padding must mask the KEY axis, not the query axis
    add = (1.0 - mask.astype(np.float32))[:, None, None, :] * -1e9
    for l in range(n_layers):
        p = f"bert.encoder.layer.{l}."
        q = x @ P[p + "attention.self.query.weight"] + P[p + "attention.self.query.bias"]
        k = x @ P[p + "attention.self.key.weight"] + P[p + "attention.self.key.bias"]
        v = x @ P[p + "attention.self.value.weight"] + P[p + "attention.self.value.bias"]
        b, s, _ = q.shape
        q = q.reshape(b, s, n_heads, hd).transpose(0, 2, 1, 3)
        k = k.reshape(b, s, n_heads, hd).transpose(0, 2, 1, 3)
        v = v.reshape(b, s, n_heads, hd).transpose(0, 2, 1, 3)
        sc = q @ k.transpose(0, 1, 3, 2) / np.sqrt(hd) + add
        sc = sc - sc.max(-1, keepdims=True)
        a = np.exp(sc); a /= a.sum(-1, keepdims=True)
        ctx = (a @ v).transpose(0, 2, 1, 3).reshape(b, s, d)
        h = ctx @ P[p + "attention.output.dense.weight"] + P[p + "attention.output.dense.bias"]
        x = layernorm(x + h, P[p + "attention.output.LayerNorm.weight"],
                      P[p + "attention.output.LayerNorm.bias"])
        f = gelu(x @ P[p + "intermediate.dense.weight"] + P[p + "intermediate.dense.bias"])
        h = f @ P[p + "output.dense.weight"] + P[p + "output.dense.bias"]
        x = layernorm(x + h, P[p + "output.LayerNorm.weight"], P[p + "output.LayerNorm.bias"])

    cls = x[:, 0]
    pooled = np.tanh(cls @ P["bert.pooler.dense.weight"] + P["bert.pooler.dense.bias"])
    return pooled @ P["classifier.weight"] + P["classifier.bias"]


def main():
    P = load_params(MODEL)
    print("params:", len(P), "| classifier", P["classifier.weight"].shape)

    tok = AutoTokenizer.from_pretrained(TOK)
    s = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])

    texts = [
        "$AAPL surges after record quarterly earnings beat",
        "Tesla misses delivery estimates, shares slump",
        "Company says annual meeting will be held in May",
        "Bitcoin ETF inflows hit record high as institutions pile in",
        "JPMorgan cuts price target on Beyond Meat",
    ]
    e = tok(texts, truncation=True, max_length=48, padding="max_length", return_tensors="np")
    ref = s.run(None, {"input_ids": e["input_ids"], "attention_mask": e["attention_mask"]})[0]

    mine = forward(P, e["input_ids"], e["attention_mask"])
    diff = np.abs(ref - mine).max()
    same = (ref.argmax(-1) == mine.argmax(-1)).all()
    print(f"max |onnx - numpy| = {diff:.5f}   argmax match: {same}")
    for t, r, m in zip(texts, ref, mine):
        print(f"  onnx={['neg','neu','pos'][r.argmax()]} numpy={['neg','neu','pos'][m.argmax()]}"
              f"  | {t[:52]}")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
