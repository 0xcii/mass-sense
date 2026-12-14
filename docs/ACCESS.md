# 使用权模型：自己 Mint，自己激活，全程 Robinhood Chain

## 三个动作

| 动作 | 谁做 | 花什么 | 上链吗 |
|---|---|---|---|
| `claim()` | 用户 | 只有 gas（约 $0.003） | 是，铸造 1 张不可转让许可证 |
| `activate(tokenId)` | 用户 | 0.002 ETH / 30 天（约 $2.95） | 是，`activeUntil` 延长 30 天 |
| 使用 API | 用户 | 消耗配额（每期 1000 次） | 否，签名换 token |

没有管理员审批，没有邀请码，没有额度分配。合约里没有任何一个函数需要你点头，用户自己就能走完全程。

## 合约

`contracts/UsageLicense.sol` — 单文件、无依赖、4.9 KB。

```
claim()                    一人一张，重复 claim 直接 revert
activate(tokenId)          必须由持证人本人调用；付够费用才延长
claimAndActivate()         新用户一次交易搞定（省一次签名）
isActive(address)          → (bool, until)，服务端只读这一个函数
renew 语义                 提前续费从原到期日往后加，不会吞掉剩余时间
transferFrom / approve     全部 revert NotTransferable
setFee / withdraw / …      仅 owner
```

**为什么不可转让**：这是“使用权”不是资产。可转让就会变成投机品，而且转手后服务端配额对不上。如果以后想做二级市场，那是另一个合约（凭证），不是这个。

## 服务端

`service/app.py`：

```bash
LICENSE_ADDRESS=0x... SECRET=$(openssl rand -hex 32) PERIOD_QUOTA=1000 \
uvicorn service.app:app --port 8099
```

| 端点 | 行为 |
|---|---|
| `POST /v1/access` | 验钱包签名 → 读 `isActive` → 未激活返回 `402` → 发 7 天 token + 当期配额 |
| `POST /v1/sentiment` | 扣配额 → 返回标签和概率；许可证过期立刻 `402` |
| `GET /v1/license/{addr}` | 查链上状态，不用登录 |
| `GET /v1/usage` | 剩余额度 |

配额按激活周期刷新：`until` 变了就重置成 1000，没变就只扣不补。续费多次不会重复发配额。

## 收入

- 激活费 0.002 ETH（$2.95）/ 30 天，直接进 treasury，`withdraw()` 提走
- 改价：`setFee(fee, period)`，只有你能调
- 定价参考：每期 1000 次 ≈ $0.003/次，比调用 OpenAI 便宜两个数量级，毛利率接近 100%

老实说：这只有在有人真的会用的时候才有收入。100 个活跃用户 = $295/月。

## 成本

| 项目 | 实测 |
|---|---|
| 部署合约 | 1,312,272 gas = **$0.039** |
| 模型 10 笔 calldata | 120.0M gas = **$3.54** |
| 用户 claim+activate | 103,000 gas = **$0.003**（用户自付） |
| **上线合计** | **≈ $3.58** |

## Mass 里怎么接（可选）

不接也能用——用户直接访问你的页面，连钱包、claim、activate。要接进 Mass 只需要：

1. 一个「激活使用权」按钮 → 调 `claimAndActivate()`，`value = activationFee()`
2. 一个「使用」入口 → 签名换 token → 调 `/v1/sentiment`
3. 想给 Mass 会员免费用：后端留一个代付钱包，替会员调 `claimAndActivate()`——每张你出 $0.003 gas + $2.95 激活费，会员在 Mass 里点一次就到账。

## 运维

| 动作 | 命令 |
|---|---|
| 部署 | `PRIVATE_KEY=... python contracts/deploy_license.py` |
| 提现 | 合约 `withdraw()` |
| 改价 | `setFee(wei, seconds)` |
| 查状态 | `GET /v1/license/0x...` 或 Blockscout |

## 边界

- 许可证绑钱包，**换钱包等于重新买**。这是设计选择，不是缺陷。
- 每 120 秒查一次链，激活后最长 2 分钟生效；要更快调小 `PASS_CACHE_TTL`。
- 配额在服务端 sqlite，链上只管“是否有效”。服务端崩了，用户权益还在，但配额记录要备份。
- 中文模型 76.2% 明显弱于英文 81.6%，中文档位如果要单独定价应该更低。
