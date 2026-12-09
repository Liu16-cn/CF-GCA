"""
计算 CFGCA 模型的参数量。
使用方法: python calc_params.py
"""
import sys
sys.path.insert(0, "src")

import torch
from configs.base import Config
from models.networks import CFGCA, ContrastiveGatedLayer


def count_params(model: torch.nn.Module, prefix: str = "") -> dict:
    """递归统计模型各子模块的参数量"""
    result = {}
    total = 0
    trainable = 0

    for name, child in model.named_children():
        child_prefix = f"{prefix}.{name}" if prefix else name
        child_total = sum(p.numel() for p in child.parameters())
        child_trainable = sum(p.numel() for p in child.parameters() if p.requires_grad)

        if child_total > 0:
            result[child_prefix] = {
                "total": child_total,
                "trainable": child_trainable,
                "frozen": child_total - child_trainable,
            }

        total += child_total
        trainable += child_trainable

    # 直接参数 (无子模块)
    direct_params = sum(p.numel() for p in model.parameters() if not hasattr(model, '_modules') or not model._modules)
    if direct_params > 0 and prefix:
        result[f"{prefix}(direct)"] = {"total": direct_params, "trainable": direct_params}

    return result


def format_num(n: int) -> str:
    """格式化数字"""
    if n >= 1e6:
        return f"{n/1e6:.2f}M"
    elif n >= 1e3:
        return f"{n/1e3:.2f}K"
    return str(n)


def main():
    print("=" * 80)
    print("CFGCA 模型参数量统计")
    print("=" * 80)

    # 创建默认配置
    cfg = Config()

    print(f"\n默认配置 (Config):")
    print(f"  text_encoder_type:  {cfg.text_encoder_type}  (BERT base)")
    print(f"  text_encoder_dim:   {cfg.text_encoder_dim}")
    print(f"  audio_encoder_type: {cfg.audio_encoder_type} (HuBERT Base)")
    print(f"  audio_encoder_dim:  {cfg.audio_encoder_dim}")
    print(f"  fusion_dim:         {cfg.fusion_dim}")
    print(f"  num_attention_head: {cfg.num_attention_head}")
    print(f"  dropout:            {cfg.dropout}")
    print(f"  linear_layer_output:{cfg.linear_layer_output}")
    print(f"  num_classes:        {cfg.num_classes}")
    print(f"  contrastive_projection_dim: 256")

    # --- 单独统计 ContrastiveGatedLayer ---
    print("\n" + "-" * 80)
    print("1. ContrastiveGatedLayer (单层)")
    print("-" * 80)
    gate_layer = ContrastiveGatedLayer(
        d_model=cfg.fusion_dim,
        nhead=cfg.num_attention_head,
        dropout=cfg.dropout,
        dim_feedforward=2048,
    )
    for name, stats in sorted(count_params(gate_layer).items()):
        print(f"  {name:30s} Total: {format_num(stats['total']):>10s}  Trainable: {format_num(stats['trainable']):>10s}")
    gate_total = sum(p.numel() for p in gate_layer.parameters())
    print(f"  {'TOTAL':30s} Total: {format_num(gate_total):>10s}")

    # --- 创建完整模型 ---
    print("\n" + "-" * 80)
    print("2. CFGCA 完整模型")
    print("-" * 80)

    model = CFGCA(cfg, device="cpu")

    # 统计各子模块
    submodule_stats = {}
    for name, child in model.named_children():
        child_total = sum(p.numel() for p in child.parameters())
        child_trainable = sum(p.numel() for p in child.parameters() if p.requires_grad)
        submodule_stats[name] = {
            "total": child_total,
            "trainable": child_trainable,
            "frozen": child_total - child_trainable,
        }

    # 排序输出
    for name, stats in sorted(submodule_stats.items(), key=lambda x: -x[1]["total"]):
        print(f"  {name:35s} Total: {format_num(stats['total']):>10s}  "
              f"Trainable: {format_num(stats['trainable']):>10s}  "
              f"Frozen: {format_num(stats['frozen']):>10s}")

    # === 详细展开关键模块 ===
    print("\n" + "-" * 80)
    print("3. 子模块详细展开")
    print("-" * 80)

    # text_encoder details
    print(f"\n  [text_encoder] BERT-base-uncased:")
    for name, child in model.text_encoder.named_children():
        child_total = sum(p.numel() for p in child.parameters())
        if child_total > 0:
            print(f"    {name:30s} {format_num(child_total):>10s}")

    # audio_encoder details
    print(f"\n  [audio_encoder] HuBERT Base (via torchaudio):")
    for name, child in model.audio_encoder.named_children():
        child_total = sum(p.numel() for p in child.parameters())
        if child_total > 0:
            print(f"    {name:30s} {format_num(child_total):>10s}")

    # shared contrastive/similarity projection
    print(f"\n  [shared contrastive/similarity projection]:")
    proj_total = sum(p.numel() for p in model.cl_proj.parameters())
    print(f"    cl_proj (768->{model.similarity_projection_dim}):            {format_num(proj_total):>10s}")

    # classification head
    print(f"\n  [classification head]:")
    for i in range(len(cfg.linear_layer_output)):
        lin = getattr(model, f"linear_{i}")
        print(f"    linear_{i} (768->{cfg.linear_layer_output[i]}):      {format_num(sum(p.numel() for p in lin.parameters())):>10s}")
    print(f"    classifier ({cfg.linear_layer_output[-1] if cfg.linear_layer_output else 768}->{cfg.num_classes}):     {format_num(sum(p.numel() for p in model.classifer.parameters())):>10s}")

    # === 总计 ===
    print("\n" + "=" * 80)
    print("总计 (Total)")
    print("=" * 80)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    print(f"  总参数量:       {format_num(total_params):>12s}  ({total_params:,})")
    print(f"  可训练参数:     {format_num(trainable_params):>12s}  ({trainable_params:,})")
    print(f"  冻结参数:        {format_num(frozen_params):>12s}  ({frozen_params:,})")
    print(f"  可训练比例:     {trainable_params/total_params*100:.2f}%")

    # --- 仅 CFGCA 新增部分 (不含 backbone) ---
    print("\n" + "-" * 80)
    print("CFGCA 新增部分 (不含 BERT + HuBERT backbone)")
    print("-" * 80)
    backbone_total = (sum(p.numel() for p in model.text_encoder.parameters()) +
                      sum(p.numel() for p in model.audio_encoder.parameters()))
    added_total = total_params - backbone_total

    print(f"  BERT backbone:        {format_num(sum(p.numel() for p in model.text_encoder.parameters())):>10s}")
    print(f"  HuBERT backbone:      {format_num(sum(p.numel() for p in model.audio_encoder.parameters())):>10s}")
    print(f"  新增融合模块:         {format_num(added_total):>10s} ({added_total:,})")
    print("=" * 80)


if __name__ == "__main__":
    main()
