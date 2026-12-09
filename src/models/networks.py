import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.base import Config
from .modules import (
    build_audio_encoder,
    build_text_encoder,
    configure_audio_trainable,
)

# ---------------------------------------------------------
# 新增模块：门控跨模态注意力层
# ---------------------------------------------------------
class ContrastiveGatedLayer(nn.Module):
    """
    对比增强型门控交叉注意力层
    创新点：门控权重不仅由特征决定，还受到模态间对比相似度的显式引导

    The similarity feedback enters the gate as ``beta * similarity``, where
    ``beta`` (``sim_scale``) is either a learned scalar (default) or a fixed
    constant. Freezing it (``trainable_sim_scale=False``) is what the beta
    sensitivity sweep uses: it keeps the mechanism identical and only varies the
    feedback strength.

    ``sim_fusion`` controls **where** the feedback acts:

    * ``"logit_bias"`` (default, the originally submitted mechanism): the
      similarity is added to the gate logit before the sigmoid. A learned
      ``beta`` close to 1 lets the sigmoid saturate, so the similarity can change
      by tens of percent while the gate barely moves (measured: 28% similarity
      drop -> 0.9% gate change).
    * ``"attention_scale"``: the similarity multiplies the cross-modal message,
      ``message * clamp(1 + beta * similarity, min=0)``. This is multiplicative
      and does not saturate, so an inconsistent pair can actually switch the
      cross-modal message off.
    """

    SIM_FUSION_CHOICES = ("logit_bias", "attention_scale")

    def __init__(self, d_model, nhead, dropout=0.1, dim_feedforward=2048,
                 use_gating=True, use_cross_attention=True,
                 sim_scale_init=1.0, trainable_sim_scale=True,
                 sim_fusion="logit_bias"):
        super().__init__()
        if sim_fusion not in self.SIM_FUSION_CHOICES:
            raise ValueError(
                "sim_fusion must be one of {}, got {!r}".format(
                    self.SIM_FUSION_CHOICES, sim_fusion
                )
            )
        self.sim_fusion = sim_fusion
        # Component-ablation switches (keep parameters identical across
        # variants so the ablations isolate behavior, not capacity).
        self.use_gating = use_gating
        self.use_cross_attention = use_cross_attention
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        
        # 门控网络：输入 [Query; Attn_Output]，并引入相似度标量
        # 我们增加一个额外的参数来学习相似度分数的贡献
        self.gate_fc = nn.Linear(d_model * 2, d_model)
        # beta: 相似度反馈强度（可学习标量；扫描时冻结为常数）
        self.sim_scale = nn.Parameter(
            torch.tensor([float(sim_scale_init)], dtype=torch.float32),
            requires_grad=bool(trainable_sim_scale),
        )
        
        self.sigmoid = nn.Sigmoid()
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        # FFN部分保持不变
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, query, key_value, similarity_score=None, key_padding_mask=None,
                return_gate=False):
        """
        Args:
            similarity_score: (batch, seq_len_q) 对应每个时间步的对比相似度得分
            return_gate: also return the gate tensor ``(B, L, D)`` so the gating
                behaviour can be measured (``None`` when gating is ablated).
        """
        # Step 1: Cross Attention (ablation: w/o Cross-Attn bypasses it)
        if self.use_cross_attention:
            attn_output, _ = self.cross_attn(
                query, key_value, key_value, key_padding_mask=key_padding_mask
            )
        else:
            attn_output = torch.zeros_like(query)
        
        # Step 2: 对比增强型门控 (创新点核心; ablation: w/o Gating bypasses it)
        gate = None
        if self.use_gating:
            gate_input = torch.cat([query, attn_output], dim=-1)
            gate_logit = self.gate_fc(gate_input)
            # 如果传入了对比得分，将其注入到门控逻辑中
            if similarity_score is not None and self.sim_fusion == "logit_bias":
                # similarity_score: (B, L) -> (B, L, 1) -> (B, L, D)
                # NOTE: the similarity is a *scalar per position*, broadcast over
                # the channel dimension, so it acts as a consistency bias on the
                # gate rather than a per-channel modulation.
                gate_logit = gate_logit + self.sim_scale * similarity_score.unsqueeze(-1)
            gate = self.sigmoid(gate_logit)
            message = gate * self.dropout1(attn_output)
            if similarity_score is not None and self.sim_fusion == "attention_scale":
                # Multiplicative consistency factor on the cross-modal message:
                # it does not saturate, and a negative similarity can switch the
                # message off entirely.
                alpha = (1.0 + self.sim_scale * similarity_score).clamp(min=0.0)
                message = message * alpha.unsqueeze(-1)
            fused = query + message
        else:
            fused = query + self.dropout1(attn_output)
        fused = self.norm1(fused)

        # Step 3: FFN
        fused = self.norm2(fused + self.ffn(fused))
        if return_gate:
            return fused, gate
        return fused

# ---------------------------------------------------------
# 辅助函数：对比损失 (保持不变)
# ---------------------------------------------------------
def contrastive_loss(
    text_features: torch.Tensor,
    audio_features: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    batch_size = text_features.size(0)
    text_features = F.normalize(text_features, dim=1)
    audio_features = F.normalize(audio_features, dim=1)
    logits = torch.matmul(text_features, audio_features.T) / temperature
    labels = torch.arange(batch_size, device=text_features.device)
    loss_text_to_audio = F.cross_entropy(logits, labels)
    loss_audio_to_text = F.cross_entropy(logits.T, labels)
    loss = (loss_text_to_audio + loss_audio_to_text) / 2
    return loss


def supervised_contrastive_loss(
    text_features: torch.Tensor,
    audio_features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Supervised contrastive loss (SupCon) between the two modalities.

    Each text anchor is pulled towards every audio embedding with the **same
    emotion label** in the batch and pushed away from the rest (and vice versa,
    using the transposed matrix). Unlike :func:`contrastive_loss`, which only
    aligns ``text_i`` with ``audio_i`` (instance identity, not emotion), this
    makes the shared projection space *emotion*-discriminative. That is the
    property the gate's soft-aligned similarity needs to separate consistent
    from conflicting cross-modal pairs -- the property the instance-level loss
    was measured not to provide (only a 3% similarity change under conflict).
    """
    B = text_features.size(0)
    device = text_features.device
    t = F.normalize(text_features, dim=1)
    a = F.normalize(audio_features, dim=1)
    labels = labels.reshape(B)

    pos = (labels[:, None] == labels[None, :]).float()  # (B, B)
    sim = torch.matmul(t, a.T) / temperature             # (B, B): text_i vs audio_j

    log_soft_ta = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    n_pos_ta = pos.sum(dim=1).clamp(min=1.0)
    loss_ta = -(log_soft_ta * pos).sum(dim=1) / n_pos_ta

    sim_at = sim.T                                       # audio_i vs text_j
    log_soft_at = sim_at - torch.logsumexp(sim_at, dim=1, keepdim=True)
    n_pos_at = pos.sum(dim=0).clamp(min=1.0)
    loss_at = -(log_soft_at * pos.T).sum(dim=1) / n_pos_at

    return (loss_ta.mean() + loss_at.mean()) / 2

class MemoCMT(nn.Module):
    """Official MemoCMT baseline (Khan et al., Scientific Reports 2025).

    Ported from https://github.com/tpnam0901/MemoCMT (CMT + aggregation).
    ``forward`` also accepts the extra ``return_contrastive_loss`` kwarg used by
    the shared trainer; the original MemoCMT has no contrastive branch, so it
    returns a zero contrastive loss when requested.
    """

    def __init__(
        self,
        cfg: Config,
        device: str = "cpu",
    ):
        super(MemoCMT, self).__init__()
        # Text module
        self.text_encoder = build_text_encoder(cfg.text_encoder_type)
        self.text_encoder.to(device)
        # Freeze/Unfreeze the text module
        for param in self.text_encoder.parameters():
            param.requires_grad = cfg.text_unfreeze

        # Audio module
        self.audio_encoder = build_audio_encoder(cfg)
        self.audio_encoder.to(device)

        # Freeze/Unfreeze the audio module
        for param in self.audio_encoder.parameters():
            param.requires_grad = cfg.audio_unfreeze
        self._audio_is_precomputed = (cfg.audio_encoder_type == "emotion2vec")

        # Fusion module
        self.text_attention = nn.MultiheadAttention(
            embed_dim=cfg.text_encoder_dim,
            num_heads=cfg.num_attention_head,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.text_linear = nn.Linear(cfg.text_encoder_dim, cfg.fusion_dim)
        self.text_layer_norm = nn.LayerNorm(cfg.fusion_dim)

        self.audio_attention = nn.MultiheadAttention(
            embed_dim=cfg.audio_encoder_dim,
            num_heads=cfg.num_attention_head,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.audio_linear = nn.Linear(cfg.audio_encoder_dim, cfg.fusion_dim)
        self.audio_layer_norm = nn.LayerNorm(cfg.fusion_dim)

        self.fusion_attention = nn.MultiheadAttention(
            embed_dim=cfg.fusion_dim,
            num_heads=cfg.num_attention_head,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.fusion_linear = nn.Linear(cfg.fusion_dim, cfg.fusion_dim)
        self.fusion_layer_norm = nn.LayerNorm(cfg.fusion_dim)

        self.dropout = nn.Dropout(cfg.dropout)

        self.linear_layer_output = cfg.linear_layer_output

        previous_dim = cfg.fusion_dim
        if len(cfg.linear_layer_output) > 0:
            for i, linear_layer in enumerate(cfg.linear_layer_output):
                setattr(self, f"linear_{i}", nn.Linear(previous_dim, linear_layer))
                previous_dim = linear_layer

        self.classifer = nn.Linear(previous_dim, cfg.num_classes)

        self.fusion_head_output_type = cfg.fusion_head_output_type

    def forward(
        self,
        input_text: torch.Tensor,
        input_audio: torch.Tensor,
        output_attentions: bool = False,
        return_contrastive_loss: bool = False,
        labels: torch.Tensor = None,
    ):

        text_embeddings = self.text_encoder(input_text).last_hidden_state
        if self._audio_is_precomputed:
            audio_embeddings = input_audio
        elif len(input_audio.size()) != 2:
            batch_size, num_samples = input_audio.size(0), input_audio.size(1)
            audio_embeddings = self.audio_encoder(
                input_audio.view(-1, *input_audio.shape[2:])
            ).last_hidden_state
            audio_embeddings = audio_embeddings.mean(1)
            audio_embeddings = audio_embeddings.view(
                batch_size, num_samples, *audio_embeddings.shape[1:]
            )
        else:
            audio_embeddings = self.audio_encoder(input_audio)

        # Text cross attention: text Q audio, K and V text
        text_attention, text_attn_output_weights = self.text_attention(
            audio_embeddings,
            text_embeddings,
            text_embeddings,
            average_attn_weights=False,
        )
        text_linear = self.text_linear(text_attention)
        text_norm = self.text_layer_norm(text_linear)
        text_norm = self.dropout(text_norm)

        # Audio cross attention: Q text, K and V audio
        audio_attention, audio_attn_output_weights = self.audio_attention(
            text_embeddings,
            audio_embeddings,
            audio_embeddings,
            average_attn_weights=False,
        )
        audio_linear = self.audio_linear(audio_attention)
        audio_norm = self.audio_layer_norm(audio_linear)
        audio_norm = self.dropout(audio_norm)

        # Concatenate the text and audio embeddings
        fusion_norm = torch.cat((text_norm, audio_norm), 1)
        fusion_norm = self.dropout(fusion_norm)

        # Get classification output
        if self.fusion_head_output_type == "cls":
            cls_token_final_fusion_norm = fusion_norm[:, 0, :]
        elif self.fusion_head_output_type == "mean":
            cls_token_final_fusion_norm = fusion_norm.mean(dim=1)
        elif self.fusion_head_output_type == "max":
            cls_token_final_fusion_norm = fusion_norm.max(dim=1)[0]
        elif self.fusion_head_output_type == "min":
            cls_token_final_fusion_norm = fusion_norm.min(dim=1)[0]
        else:
            raise ValueError("Invalid fusion head output type")

        # Classification head
        x = cls_token_final_fusion_norm
        x = self.dropout(x)
        for i, _ in enumerate(self.linear_layer_output):
            x = getattr(self, f"linear_{i}")(x)
            x = nn.functional.leaky_relu(x)
        x = self.dropout(x)
        out = self.classifer(x)

        if output_attentions:
            return [out, cls_token_final_fusion_norm], [
                text_attn_output_weights,
                audio_attn_output_weights,
            ]

        if return_contrastive_loss:
            contrastive_loss = out.new_zeros(())
            return (
                out,
                cls_token_final_fusion_norm,
                text_norm,
                audio_norm,
                contrastive_loss,
            )

        return out, cls_token_final_fusion_norm, text_norm, audio_norm

    def encode_audio(self, audio: torch.Tensor):
        return self.audio_encoder(audio)

    def encode_text(self, input_ids: torch.Tensor):
        return self.text_encoder(input_ids).last_hidden_state


# ---------------------------------------------------------
# 主模型：CFGCA (修改版)
# ---------------------------------------------------------
class CFGCA(nn.Module):
    def __init__(
        self,
        cfg: Config,
        device: str = "cpu",
    ):
        super(CFGCA, self).__init__()
        # Text module
        self.text_encoder = build_text_encoder(cfg.text_encoder_type)
        self.text_encoder.to(device)
        for param in self.text_encoder.parameters():
            param.requires_grad = cfg.text_unfreeze

        # Audio module
        self.audio_encoder = build_audio_encoder(cfg)
        self.audio_encoder.to(device)
        configure_audio_trainable(self.audio_encoder, cfg)
        # emotion2vec features are pre-extracted: the dataloader already returns
        # (T, 768) features, so the network must NOT run the audio encoder on them.
        self._audio_is_precomputed = (cfg.audio_encoder_type == "emotion2vec")

        # === 修改点 1: 统一维度 ===
        # 为了方便多级 Attention，通常建议将 text 和 audio 投影到相同的维度
        self.fusion_dim = cfg.fusion_dim
        self.text_proj = nn.Linear(cfg.text_encoder_dim, self.fusion_dim)
        self.audio_proj = nn.Linear(cfg.audio_encoder_dim, self.fusion_dim)
        self.ln_text = nn.LayerNorm(self.fusion_dim)
        self.ln_audio = nn.LayerNorm(self.fusion_dim)

        # === 门控交叉注意力模块 ===
        # Component-ablation switches (all enabled by default).
        self.use_similarity_feedback = getattr(cfg, "use_similarity_feedback", True)
        use_gating = getattr(cfg, "use_gating", True)
        use_cross_attention = getattr(cfg, "use_cross_attention", True)

        # Single-stream control: "dual" (default) keeps both cross-attention
        # directions; "text_guided" / "audio_guided" keep exactly one stream so
        # the necessity of the symmetric architecture can be tested.
        self.stream_mode = getattr(cfg, "stream_mode", "dual")
        if self.stream_mode not in ("dual", "text_guided", "audio_guided"):
            raise ValueError(
                "stream_mode must be one of 'dual', 'text_guided', 'audio_guided', "
                "got {!r}".format(self.stream_mode)
            )

        # beta (similarity feedback strength): learned by default, can be frozen
        # at a constant for the sensitivity sweep.
        sim_scale_init = float(getattr(cfg, "sim_scale_init", 1.0))
        trainable_sim_scale = bool(getattr(cfg, "trainable_sim_scale", True))
        # Where the feedback acts: "logit_bias" (submitted) or "attention_scale".
        sim_fusion = getattr(cfg, "sim_fusion", "logit_bias")

        # Text query Audio (Text-guided)
        self.text_fusion_layers = None
        if self.stream_mode in ("dual", "text_guided"):
            self.text_fusion_layers = ContrastiveGatedLayer(
                d_model=self.fusion_dim, nhead=cfg.num_attention_head,
                dropout=cfg.dropout, use_gating=use_gating,
                use_cross_attention=use_cross_attention,
                sim_scale_init=sim_scale_init,
                trainable_sim_scale=trainable_sim_scale,
                sim_fusion=sim_fusion,
            )

        # Audio query Text (Audio-guided)
        self.audio_fusion_layers = None
        if self.stream_mode in ("dual", "audio_guided"):
            self.audio_fusion_layers = ContrastiveGatedLayer(
                d_model=self.fusion_dim, nhead=cfg.num_attention_head,
                dropout=cfg.dropout, use_gating=use_gating,
                use_cross_attention=use_cross_attention,
                sim_scale_init=sim_scale_init,
                trainable_sim_scale=trainable_sim_scale,
                sim_fusion=sim_fusion,
            )

        # Self Attention for final fusion
        self.fusion_attention = nn.MultiheadAttention(
            embed_dim=self.fusion_dim,
            num_heads=cfg.num_attention_head,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.fusion_norm = nn.LayerNorm(self.fusion_dim)

        self.dropout = nn.Dropout(cfg.dropout)

        # Classification Head (保持不变)
        self.linear_layer_output = cfg.linear_layer_output
        previous_dim = self.fusion_dim # 因为我们会做 concat 或者 mean
        if len(cfg.linear_layer_output) > 0:
            for i, linear_layer in enumerate(cfg.linear_layer_output):
                setattr(self, f"linear_{i}", nn.Linear(previous_dim, linear_layer))
                previous_dim = linear_layer

        self.classifer = nn.Linear(previous_dim, cfg.num_classes)
        self.fusion_head_output_type = cfg.fusion_head_output_type

        # Contrastive Projection (保持不变)
        self.contrastive_temperature = getattr(cfg, 'contrastive_temperature', 0.07)
        # "instance" (submitted) or "supcon" (supervised, emotion-level)
        self.contrastive_loss_type = getattr(cfg, 'contrastive_loss_type', 'instance')

        # 相似度反馈的共享投影空间与软对齐温度
        self.similarity_projection_dim = getattr(cfg, 'similarity_projection_dim', 128)
        self.sim_temperature = getattr(cfg, 'similarity_temperature', 0.1)
        # 对比学习投影头
        self.cl_proj = nn.Linear(cfg.fusion_dim, self.similarity_projection_dim)
        # 注意：这里输入维度变成了 fusion_dim，因为我们先做了投影


    @staticmethod
    def _soft_align_similarity(q, k, q_mask, k_mask, temperature=0.1):
        """Masked, temperature-softmax-weighted soft-aligned similarity.

        For each query position, the similarity is a weighted average of its
        cosine similarities to all *valid* (non-padding) key positions, where
        the weights come from a temperature-softmax. This is a soft alignment
        between the two modalities and is robust to length mismatch, unlike a
        hard global maximum which tends to saturate and is sensitive to
        outlier / padding frames.

        Args:
            q: (B, L_q, D) L2-normalized query features.
            k: (B, L_k, D) L2-normalized key features.
            q_mask: (B, L_q) valid (non-padding) query positions.
            k_mask: (B, L_k) valid (non-padding) key positions.
            temperature: softmax temperature (lower -> closer to hard max).

        Returns:
            sim_q: (B, L_q) soft-aligned similarity of each query position.
            sim_k: (B, L_k) soft-aligned similarity of each key position.
        """
        cos = torch.matmul(q, k.transpose(1, 2))  # (B, L_q, L_k), cosine in [-1, 1]

        def _align(sim, q_pos_mask, k_pos_mask):
            # sim: (B, L_q, L_k); softmax over valid key positions
            logits = sim / temperature
            logits = logits.masked_fill(~k_pos_mask.unsqueeze(1), float('-inf'))
            weights = torch.softmax(logits, dim=-1)
            # 全被掩码的行 softmax 会产生 NaN，统一置零
            weights = torch.nan_to_num(weights, nan=0.0)
            scores = (weights * sim).sum(dim=-1)  # (B, L_q), weighted average in [-1, 1]
            scores = scores.masked_fill(~q_pos_mask, 0.0)  # 忽略 padding 查询位置
            return scores

        sim_q = _align(cos, q_mask, k_mask)                  # (B, L_t)
        sim_k = _align(cos.transpose(1, 2), k_mask, q_mask)  # (B, L_a)
        return sim_q, sim_k

    @staticmethod
    def _masked_mean(x, mask):
        """Masked mean pooling over the sequence dimension.

        Only aggregates valid (non-padding) positions, so the contrastive
        alignment is driven by real content instead of [PAD] tokens or
        silence frames.

        Args:
            x: (B, L, D) sequence features.
            mask: (B, L) valid (non-padding) positions.

        Returns:
            (B, D) mean of valid positions (fully-masked rows -> zeros).
        """
        mask = mask.unsqueeze(-1).to(x.dtype)  # (B, L, 1)
        summed = (x * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1.0)
        return summed / counts

    def forward(
        self,
        input_text: torch.Tensor,
        input_audio: torch.Tensor,
        output_attentions: bool = False,
        return_contrastive_loss: bool = True,
        return_gates: bool = False,
        labels: torch.Tensor = None,
    ):
        # 1. Encoding
        text_embeddings = self.text_encoder(input_text).last_hidden_state

        if self._audio_is_precomputed:
            # input_audio is already (B, T_audio, 768) emotion2vec features.
            audio_embeddings = input_audio
        elif len(input_audio.size()) != 2:
            batch_size, num_samples = input_audio.size(0), input_audio.size(1)
            audio_embeddings = self.audio_encoder(
                input_audio.view(-1, *input_audio.shape[2:])
            ).last_hidden_state
            audio_embeddings = audio_embeddings.mean(1) # Temporal pooling usually happens here for some audio encoders
            audio_embeddings = audio_embeddings.view(
                batch_size, num_samples, *audio_embeddings.shape[1:]
            )
        else:
            audio_embeddings = self.audio_encoder(input_audio)

        # 2. Projection to same dimension (Important for multi-stage)
        text_feat = self.ln_text(self.text_proj(text_embeddings))   # (B, L_text, D)
        audio_feat = self.ln_audio(self.audio_proj(audio_embeddings)) # (B, L_audio, D)

        # ---- Soft-aligned cross-modal similarity (feedback signal) ----
        # 将两种模态投影到共享低维相似度空间并做 L2 归一化，使点积即为余弦相似度。
        t_norm = F.normalize(self.cl_proj(text_feat), dim=-1)   # (B, L_t, D_s)
        a_norm = F.normalize(self.cl_proj(audio_feat), dim=-1)  # (B, L_a, D_s)

        # Padding masks：BERT 的 [PAD] token id 为 0；音频在预处理时在末尾补零。
        text_mask = input_text.ne(0)  # (B, L_t)
        if self._audio_is_precomputed:
            # pre-extracted features: a frame is valid if any dimension is non-zero
            audio_mask = input_audio.ne(0).any(dim=-1)  # (B, T_audio)
        elif len(input_audio.size()) != 2:
            # (B, num_samples, L_wave)：某一段样本只要波形非零即有效
            audio_mask = input_audio.ne(0).any(dim=-1)  # (B, num_samples)
        else:
            wave_mask = input_audio.ne(0)  # (B, L_wave)
            # 用自适应最大池化把波形级掩码映射到 HuBERT 帧网格，
            # 使 padding 帧不参与相似度反馈。
            audio_mask = F.adaptive_max_pool1d(
                wave_mask.float().unsqueeze(1), output_size=a_norm.size(1)
            ).squeeze(1).bool()  # (B, L_a)

        # 温度 softmax 加权的软对齐相似度（带掩码），
        # 替代原先的全局最大池化（后者容易饱和且对离群帧敏感）。
        if self.use_similarity_feedback:
            sim_ta, sim_at = self._soft_align_similarity(
                t_norm, a_norm, text_mask, audio_mask, self.sim_temperature
            )
        else:
            sim_ta = sim_at = None

        # Stream 1: Text-guided (Text queries Audio)
        curr_text_feat = text_feat
        gate_text = None
        if self.text_fusion_layers is not None:
            if return_gates:
                curr_text_feat, gate_text = self.text_fusion_layers(
                    text_feat, audio_feat, similarity_score=sim_ta, return_gate=True
                )
            else:
                curr_text_feat = self.text_fusion_layers(
                    text_feat, audio_feat, similarity_score=sim_ta
                )

        # Stream 2: Audio-guided (Audio queries Text)
        curr_audio_feat = audio_feat
        gate_audio = None
        if self.audio_fusion_layers is not None:
            if return_gates:
                curr_audio_feat, gate_audio = self.audio_fusion_layers(
                    audio_feat, text_feat, similarity_score=sim_at, return_gate=True
                )
            else:
                curr_audio_feat = self.audio_fusion_layers(
                    audio_feat, text_feat, similarity_score=sim_at
                )

        # 4. Contrastive Loss (in the SAME shared projection space as the
        #    soft-aligned similarity feedback, on the fused features)
        contrastive_loss_value = 0.0
        if return_contrastive_loss:
            text_pooled = self.cl_proj(
                self._masked_mean(curr_text_feat, text_mask)
            )
            audio_pooled = self.cl_proj(
                self._masked_mean(curr_audio_feat, audio_mask)
            )

            if self.contrastive_loss_type == "supcon" and labels is not None:
                contrastive_loss_value = supervised_contrastive_loss(
                    text_pooled, audio_pooled, labels, self.contrastive_temperature
                )
            else:
                contrastive_loss_value = contrastive_loss(
                    text_pooled, audio_pooled, self.contrastive_temperature
                )

        streams = []
        if self.text_fusion_layers is not None:
            streams.append(curr_text_feat)
        if self.audio_fusion_layers is not None:
            streams.append(curr_audio_feat)
        fused_seq = streams[0] if len(streams) == 1 else torch.cat(streams, dim=1)
        
        # Self-Attention on fused sequence (Deep Fusion)
        fused_seq, _ = self.fusion_attention(fused_seq, fused_seq, fused_seq)
        fused_seq = self.fusion_norm(fused_seq)
        fused_seq = self.dropout(fused_seq)

        # 6. Pooling for Classification
        if self.fusion_head_output_type == "cls":
            # 假设第一个token是CLS，但在concat模式下需要小心
            cls_token = fused_seq[:, 0, :] 
        elif self.fusion_head_output_type == "mean":
            cls_token = fused_seq.mean(dim=1)
        elif self.fusion_head_output_type == "max":
            cls_token = fused_seq.max(dim=1)[0]
        else:
             cls_token = fused_seq.min(dim=1)[0] # Default

        # 7. Classifier
        x = cls_token
        x = self.dropout(x)
        for i, _ in enumerate(self.linear_layer_output):
            x = getattr(self, f"linear_{i}")(x)
            x = nn.functional.leaky_relu(x)
            x = self.dropout(x)
        
        out = self.classifer(x)

        if return_gates:
            # Gate diagnostics (not used for training): ``gate_text`` is the gate
            # of the text-guided stream and therefore controls how much *audio*
            # evidence is admitted into the text representation; ``gate_audio``
            # controls how much *text* evidence enters the audio representation.
            extras = {
                "gate_text": gate_text,
                "gate_audio": gate_audio,
                "sim_ta": sim_ta,
                "sim_at": sim_at,
                "text_mask": text_mask,
                "audio_mask": audio_mask,
            }
            return out, cls_token, extras

        if output_attentions:
            # Attention weights are not exposed by the current implementation.
            return [out, cls_token], None

        if return_contrastive_loss:
            return out, cls_token, curr_text_feat, curr_audio_feat, contrastive_loss_value

        return out, cls_token, curr_text_feat, curr_audio_feat

    def get_sim_scales(self):
        """Return the learned feedback strengths ``beta`` per stream.

        Useful for logging: with ``trainable_sim_scale=True`` the value drifts
        during training, and the paper's beta analysis should report the
        converged values next to the frozen-constant sweep.
        """
        scales = {}
        if self.text_fusion_layers is not None:
            scales["text_guided"] = float(self.text_fusion_layers.sim_scale.detach().item())
        if self.audio_fusion_layers is not None:
            scales["audio_guided"] = float(self.audio_fusion_layers.sim_scale.detach().item())
        return scales

    def num_trainable_parameters(self):
        """Parameter count of the trainable part (for the efficiency table)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

class TextOnly(nn.Module):
    def __init__(
        self,
        cfg: Config,
        device: str = "cpu",
    ):
        super(TextOnly, self).__init__()
        # Text module
        self.text_encoder = build_text_encoder(cfg.text_encoder_type)
        self.text_encoder.to(device)
        # Freeze/Unfreeze the text module
        for param in self.text_encoder.parameters():
            param.requires_grad = cfg.text_unfreeze

        self.dropout = nn.Dropout(cfg.dropout)

        self.linear_layer_output = cfg.linear_layer_output

        previous_dim = cfg.text_encoder_dim
        if len(cfg.linear_layer_output) > 0:
            for i, linear_layer in enumerate(cfg.linear_layer_output):
                setattr(self, f"linear_{i}", nn.Linear(previous_dim, linear_layer))
                previous_dim = linear_layer

        self.classifer = nn.Linear(previous_dim, cfg.num_classes)

        self.fusion_head_output_type = cfg.fusion_head_output_type

    def forward(
        self,
        input_text: torch.Tensor,
        input_audio: torch.Tensor,
        output_attentions: bool = False,
    ):

        text_embeddings = self.text_encoder(input_text).last_hidden_state
        fusion_norm = self.dropout(text_embeddings)

        # Get classification output
        if self.fusion_head_output_type == "cls":
            cls_token_final_fusion_norm = fusion_norm[:, 0, :]
        elif self.fusion_head_output_type == "mean":
            cls_token_final_fusion_norm = fusion_norm.mean(dim=1)
        elif self.fusion_head_output_type == "max":
            cls_token_final_fusion_norm = fusion_norm.max(dim=1)[0]
        elif self.fusion_head_output_type == "min":
            cls_token_final_fusion_norm = fusion_norm.min(dim=1)[0]
        else:
            raise ValueError("Invalid fusion head output type")

        # Classification head
        x = cls_token_final_fusion_norm
        x = self.dropout(x)
        for i, _ in enumerate(self.linear_layer_output):
            x = getattr(self, f"linear_{i}")(x)
            x = nn.functional.leaky_relu(x)
        x = self.dropout(x)
        out = self.classifer(x)

        return out, cls_token_final_fusion_norm


class AudioOnly(nn.Module):
    def __init__(
        self,
        cfg: Config,
        device: str = "cpu",
    ):
        super(AudioOnly, self).__init__()

        # Audio module
        self.audio_encoder = build_audio_encoder(cfg)
        self.audio_encoder.to(device)

        # Freeze/Unfreeze the audio module
        for param in self.audio_encoder.parameters():
            param.requires_grad = cfg.audio_unfreeze

        self.linear_layer_output = cfg.linear_layer_output

        self.dropout = nn.Dropout(cfg.dropout)

        previous_dim = cfg.audio_encoder_dim
        if len(cfg.linear_layer_output) > 0:
            for i, linear_layer in enumerate(cfg.linear_layer_output):
                setattr(self, f"linear_{i}", nn.Linear(previous_dim, linear_layer))
                previous_dim = linear_layer

        self.classifer = nn.Linear(previous_dim, cfg.num_classes)

        self.fusion_head_output_type = cfg.fusion_head_output_type

    def forward(
        self,
        input_text: torch.Tensor,
        input_audio: torch.Tensor,
        output_attentions: bool = False,
    ):

        if len(input_audio.size()) != 2:
            batch_size, num_samples = input_audio.size(0), input_audio.size(1)
            audio_embeddings = self.audio_encoder(
                input_audio.view(-1, *input_audio.shape[2:])
            ).last_hidden_state
            audio_embeddings = audio_embeddings.mean(1)
            audio_embeddings = audio_embeddings.view(
                batch_size, num_samples, *audio_embeddings.shape[1:]
            )
        else:
            audio_embeddings = self.audio_encoder(input_audio)

        fusion_norm = self.dropout(audio_embeddings)

        # Get classification output
        if self.fusion_head_output_type == "cls":
            cls_token_final_fusion_norm = fusion_norm[:, 0, :]
        elif self.fusion_head_output_type == "mean":
            cls_token_final_fusion_norm = fusion_norm.mean(dim=1)
        elif self.fusion_head_output_type == "max":
            cls_token_final_fusion_norm = fusion_norm.max(dim=1)[0]
        elif self.fusion_head_output_type == "min":
            cls_token_final_fusion_norm = fusion_norm.min(dim=1)[0]
        else:
            raise ValueError("Invalid fusion head output type")

        # Classification head
        x = cls_token_final_fusion_norm
        x = self.dropout(x)
        for i, _ in enumerate(self.linear_layer_output):
            x = getattr(self, f"linear_{i}")(x)
            x = nn.functional.leaky_relu(x)
        x = self.dropout(x)
        out = self.classifer(x)

        return out, cls_token_final_fusion_norm
