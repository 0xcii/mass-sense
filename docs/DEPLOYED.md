# 已部署：Robinhood Chain 主网

部署时间 2026-12-14，链 ID **4663**。

## 合约

| | |
|---|---|
| UsageLicense | `0xFCD79e06B877F5A0F098ee5b9d33c9cF5923af0F` |
| 部署 tx | `6f8fe070e4b623e980aea1aa6de560c7af9f5e06cd28f3ec0fe065b01a8df3c3` |
| owner | `0x992FBe7E23594fB14a17f69B23319Bd9d3ef777f`（部署密钥，建议尽快转移） |
| treasury | `0x691Fd95c29bFa997c981EBC97C59341065A7E4E8` |
| 源码验证 | ✅ Blockscout 已公开，solc v0.8.26、optimizer 200、evmVersion cancun |
| 激活费 | 0.002 ETH / 30 天 |
| 浏览器 | https://robinhoodchain.blockscout.com/address/0xFCD79e06B877F5A0F098ee5b9d33c9cF5923af0F |
| 收款变更 tx | `684edf45fc2ba4541e2bf8c44ac70226ceeeb10db81c7fe78657338b5039b42e` |

已实测走通一遍：`claim()` → `activate(1)` → 服务端读到 `active: true` → 换 token → 调用情绪接口 → `withdraw()` 取回测试费。合约现余额 0。

## 模型数据

**50 笔交易**，2.98 MB，全部 calldata，无合约无存储：

| 文件 | 交易数 | 字节 |
|---|---|---|
| SPEC.md | 1 | 4,024 |
| en-v2-int8.onnx | 33 | 2,056,344 |
| en-vocab.txt | 2 | 82,584 |
| zh-v2-int8.onnx | 13 | 824,728 |
| zh-vocab.txt | 1 | 9,133 |

首笔 `8038c767769eeb93ded1df0180fd3ca212513505f5f39936b0e51924792dd614`
末笔 `f1ae68ddfefef1109d94b4ee35e738d77a67658fdd2c0fe807be4e594666f528`
完整清单：`out/deploy-rhc.json`

**验证方式**（任何人都能跑）：

```bash
python scripts/verify_rhc.py      # 只读 RPC，把 4 个文件重建出来对 sha256
# -> VERIFIED: every file rebuilt from chain data matches the manifest
```

## 实际花费

| 项目 | 金额 |
|---|---|
| 合约部署 | $0.038 |
| 模型 50 笔 | $3.52 |
| 实测 claim + activate（已取回） | $0.01 |
| **合计** | **$3.57** |

充了 $12，部署完剩 **$8.29**（0.00561 ETH），在同一个地址上。

## 接服务

```bash
LICENSE_ADDRESS=0xFCD79e06B877F5A0F098ee5b9d33c9cF5923af0F \
SECRET=$(openssl rand -hex 32) PERIOD_QUOTA=1000 \
uvicorn service.app:app --port 8099
```

## 后续升级怎么走

合约没有代理，这是刻意的——升级路径是**并列新合约**，不是原地改：

| 想改什么 | 现在的做法 |
|---|---|
| 价格 / 周期 | `setFee(wei, seconds)`，立刻生效，不用重部署 |
| 收款地址 | `setTreasury(addr)` |
| 控制权 | `transferOwnership(addr)` |
| 加新功能（如按次计费、退款、白名单） | 部署 v2 合约，服务端切 `LICENSE_ADDRESS` 即可；模型数据不动，同一份 calldata 两个合约都能读 |
| 换新模型 | 重新跑 `deploy_rhc.py`，或只追加差异分块（头部有文件号+序号，可以续传） |

**升级时一定要留意的点**：旧合约上仍有用户激活中的许可证。切到 v2 后要么让 v2 读取旧合约（`isActive` 双查），要么给老用户补发。这行代码在 `service/app.py` 的 `onchain_license()`，是最容易改的扩展点。

## 已知短板

- 中文模型 76.2%，英文 81.6%
- 加密圈措辞仍会出错：「Bitcoin ETF outflows accelerate」被判成 positive 0.97，因为它没见过这种主语搭配
- 服务端配额在 sqlite，链上只存"是否有效"；备份 `out/service.sqlite3`


## 演示与传播资产

| 文件 | 用途 |
|---|---|
| `demo/index.html` | 单文件演示页：模型介绍、钱包连接、`claimAndActivate()`、实时情绪分析 |
| `docs/LAUNCH.md` | 10 条 X 线程 + 长文版 |

演示页本地运行：

```bash
uvicorn service.app:app --port 8099        # 推理服务
cd demo && python -m http.server 8100      # 静态页
# 打开 http://127.0.0.1:8100
```

页面里的 `CFG.apiBase` 指向推理服务；上线时改成你的域名。静态文件没有任何依赖，可直接丢进 Mass 的静态目录。

## 源码验证记录

- 合约已通过 Blockscout 验证：solc `v0.8.26+commit.8a97fa7a`，optimizer 200，evmVersion `cancun`
- 构造参数：`("Mass AI License","MASSAI","https://mass.holly.ink/license/", 0x992F…777f, 2000000000000000, 2592000)`
- 页面：https://robinhoodchain.blockscout.com/address/0xFCD79e06B877F5A0F098ee5b9d33c9cF5923af0F?tab=contract

## 浏览器本地推理（2026-12-14 补上）

之前演示页调用的是本机服务，模型虽然上链了，推理仍在服务器。现在补上了最后一段：

- `demo/infer.js` 用 300 行手写代码完成 **ONNX 解析 → int8 反量化 → 2 层 BERT 前向**，不依赖 onnxruntime
- 页面从 RPC 拉 35 笔交易（英文 33 + 词表 2），拼接、校验 sha256、本地计算
- 冷启动 **2.7 s**（下载 + 校验 + 解析），单条推理 **约 30 ms**，热态一整批 58 ms
- 中文模型同样支持（13 笔 + 1 笔词表）

**正确性**：与 onnxruntime 在 500 条留出数据上对比，argmax 一致率 **99.4%**，准确率 0.834 vs 0.832，logit 最大偏差 0.02–0.06（int8 激活量化噪声）。

所以现在页面打开后：没有服务器、没有 API key、没有许可证，模型字节从链上下来，在你的标签页里跑完。
