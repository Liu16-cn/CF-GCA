# MIUST 同协议复现（session-disjoint，修掉 val=test 泄漏）

本目录把 [HANLM15/MIUST](https://github.com/HANLM15/MIUST) 的 IEMOCAP 实验搬进来，
并做了**一处协议修复**，使其满足编辑的要求（模型选择不得使用留出测试 session）。

## 与官方代码的差异（唯一一处）

官方 `dataloader.py` 里 `val_data` 和 `test_data` **都是 `[test_sess]`（同一个留出 session）**，
训练循环按验证集 WA 选最优 checkpoint 再报测试 → 即"在测试 session 上选点"。

本版本改为：**验证集从 4 个训练 session 里按标签分层切 10%**（`val_ratio=0.1`，
`val_seed=0`），留出 session 只用于最终测试。其余（模型、损失、优化器、epoch、seed=53）
与官方完全一致。

## 需要下载的数据（Google Drive，仓库里只有 README 占位）

| 目录 | 内容 | 链接 |
|---|---|---|
| `emotion2vec_iemocap/` | emotion2vec 音频特征 `.npy`（Session1–5 子目录） | https://drive.google.com/drive/folders/1y06bXPpAYkors72uJS4niUx9a5moFIm7 |
| `bert_iemocap_wordlevel/` | BERT 词级文本特征 `.npy` | https://drive.google.com/drive/folders/1LM4x2k7XzsOvj59A_eFgsnDV8uA-kkx2 |

注意：AutoDL 国内服务器通常访问不了 Google Drive，需本地（科学上网）下载后 scp/上传，
目录名与 `config.yml` 里保持一致。官方配置里文本目录写的是 `bert_iemocap_wordlevel`，
如果 Google Drive 解压出来叫 `bert_iemocap`，重命名或改 `config.yml` 的 `text_dir` 均可。

`iemocap_csv/`（Session1–5.csv，含 utterance id 与情感标签）不在本仓库，从官方
[MIUST 仓库](https://github.com/HANLM15/MIUST) 的 `IEMOCAP_exp/iemocap_csv/` 拷贝即可。

## 运行

```bash
# 环境：python 3.8 + torch 2.2+ + numpy + scikit-learn + pyyaml（MemoCMT 环境即可）
cd miust_baseline
python run_miust_sd.py --config config.yml --seed 53
# 多 seed（跑 run-to-run 波动，与 CF-GCA 的 seed 0,1,2 对齐）：
for s in 0 1 2; do python run_miust_sd.py --config config.yml --seed $s --output output/seed$s; done
```

输出：每个 fold 的 WA / UA / W-F1，以及 5 折均值，存到 `output/*/results.txt`。

## 指标口径（与本文对齐）

复现脚本现在输出**四件套**：WA（总体准确率）、**UA（= 本文 UW-ACC）**、
**Macro-F1（= 本文 Macro-F1）**、W-F1（加权 F1）。

- 主对齐指标：**UA = UW-ACC**（balanced accuracy）与 **Macro-F1**，与 CF-GCA 完全同名同义。
- WA 供完整参考；W-F1 是 MIUST 原文用的加权 F1（≠ Macro-F1），保留以备对照。
- 官方摘要报的 78.79% 是 UA、77.82% 是 W-F1、77.78% 是 WA。

## 公平性声明（写回复信用）

MIUST 用 **emotion2vec**（音频）+ **BERT 词级**（文本）；本文 CF-GCA / MemoCMT 用
**HuBERT**（音频）+ **BERT**。协议（LOSO + 验证集取自训练 session）已对齐，但**音频编码器
不同**，这一点必须在正文/回复信中说明——MIUST 与本文的性能差同时反映架构和编码器差异。
