# coding: utf-8
"""M4w: adopsi mekanisme MTL Wu dkk. (2021) ke AMRBART-ID.

Wu, Zhou, Qu, Gu, Li, Zhong, Long (2021), "Improving AMR parsing by exploiting the dependency
parsing as an auxiliary task", Multimedia Tools and Applications 80(20):30827-30838.

Beda dengan M3/M4 (modeling_mtl.py, "scaffold"):

  M3/M4 : satu encoder mBART dipakai bersama; head biaffine di output encoder itu; head dibuang
          saat inferensi; L = L_amr + lambda * L_dep (lambda tetap).
  M4w   : 1) ENCODER DEPENDENSI TERPISAH, K lapis, diinisialisasi dari lapis 1..K encoder mBART.
             Embedding (token, posisi, layernorm_embedding) di-share penuh (hard sharing).
             Lapis 1..S (S = 3, seperti Wu §4.2) diikat SECARA SOFT ke lapis 1..S encoder AMR
             lewat penalti jarak L2 antarparameter, L_theta.
          2) ATTENTION FUSION (Wu §4.3): representasi AMR h^a meng-attend h^d (output encoder
             dependensi), o = Attn(q=h^a, k=v=h^d), lalu fused = Linear([h^a; o]) masuk ke
             cross-attention decoder. Encoder dependensi + fusion DIPAKAI SAAT INFERENSI
             (pohon dependensi tidak dibutuhkan saat inferensi; head biaffine tidak dipakai).
          3) LOSS DINAMIS (Wu persamaan 9): L = L_amr + lambda_d * L_dep^2 + lambda_theta * L_theta
             (lambda_d = lambda_theta = 0,01). Dihitung di Seq2SeqTrainer.compute_loss.

Inisialisasi identitas: Linear([h^a; o]) diparametrisasi sebagai h^a + P([h^a; o]) dengan P
nol di awal -- fungsi yang sama dengan Linear berbobot [I | 0], tetapi h^a lolos dengan presisi
penuh di fp16. Di langkah 0 keluaran encoder = h^a persis, jadi model identik dengan mBART
pralatih (diuji di uji_m4w.py).

Inisialisasi modul baru TIDAK terjadi di __init__ (from_pretrained menimpa Linear yang hilang
dengan init normal). main.py memanggil m4w_init_from_amr_encoder() bila checkpoint yang dimuat
belum punya bobot M4w (titik awal mbart-concat-pretrained). Saat resume, Trainer menimpa semua
bobot dengan isi checkpoint; saat evaluasi, bobot M4w dimuat dari checkpoint terlatih.

Ablation M4w-share (config.m4w_fusion = False): fusion tidak dipanggil, decoder membaca h^a. Modul
dep_fusion tetap dibuat (urutan bilangan acak init head sama dengan M4w) tetapi tidak pernah menerima
gradien. Encoder dependensi hanya dihitung saat L_dep dibutuhkan, jadi inferensi = mBART biasa.
"""
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
import torch.utils.checkpoint

from transformers.modeling_outputs import BaseModelOutput
from model_interface.modeling_bart import (
    MBartForConditionalGeneration,
    MBartEncoderLayer,
    MBartAttention,
    _expand_mask,
)
from model_interface.modeling_mtl import BiaffineDepHead, Seq2SeqLMOutputWithDep

M4W_PREFIXES = ("dep_encoder.", "dep_fusion.", "dep_head.")


@dataclass
class M4wEncoderOutput(BaseModelOutput):
    """last_hidden_state = fused (yang dibaca decoder); dep_hidden_state = h^d (untuk head)."""
    dep_hidden_state: Optional[torch.FloatTensor] = None
    amr_hidden_state: Optional[torch.FloatTensor] = None


@dataclass
class Seq2SeqLMOutputWu(Seq2SeqLMOutputWithDep):
    theta_loss: Optional[torch.FloatTensor] = None


class DepEncoder(nn.Module):
    """K lapis MBartEncoderLayer + layer_norm akhir (pre-LN seperti encoder mBART)."""

    def __init__(self, config, n_layers):
        super().__init__()
        self.layers = nn.ModuleList([MBartEncoderLayer(config) for _ in range(n_layers)])
        self.layer_norm = nn.LayerNorm(config.d_model)

    def forward(self, hidden_states, ext_mask, grad_ckpt=False):
        for layer in self.layers:
            if grad_ckpt:
                def fwd(h, m, _layer=layer):
                    return _layer(h, m, None, False)[0]
                hidden_states = torch.utils.checkpoint.checkpoint(fwd, hidden_states, ext_mask)
            else:
                hidden_states = layer(hidden_states, ext_mask, layer_head_mask=None)[0]
        return self.layer_norm(hidden_states)


class AttentionFusion(nn.Module):
    """o = MultiHeadAttn(q=h^a, k=v=h^d);  fused = h^a + P([h^a; o]),  P = 0 saat inisialisasi."""

    def __init__(self, config):
        super().__init__()
        d = config.d_model
        self.attn = MBartAttention(d, config.encoder_attention_heads, dropout=config.attention_dropout)
        self.proj = nn.Linear(2 * d, d)
        self.dropout = config.dropout

    def reset_identity(self):
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.bias.zero_()

    def forward(self, h_a, h_d, ext_mask):
        o, _, _ = self.attn(hidden_states=h_a, key_value_states=h_d, attention_mask=ext_mask)
        o = nn.functional.dropout(o, p=self.dropout, training=self.training)
        return h_a + self.proj(torch.cat([h_a, o], dim=-1))


class _EncoderView:
    """Pengganti get_encoder() untuk generate(): mBART encoder -> encoder dep -> fusion.

    Bukan nn.Module (tidak menambah parameter / kunci state_dict). generate() transformers 4.21
    memanggil encoder(**kwargs) dengan input_ids, attention_mask, return_dict, dst.
    """
    main_input_name = "input_ids"

    def __init__(self, model):
        self._m = model

    def __call__(self, input_ids=None, attention_mask=None, head_mask=None, inputs_embeds=None,
                 output_attentions=None, output_hidden_states=None, return_dict=True, **kwargs):
        return self._m.m4w_encode(input_ids, attention_mask, head_mask=head_mask, inputs_embeds=inputs_embeds,
                                  output_attentions=output_attentions,
                                  output_hidden_states=output_hidden_states)


class MBartForAMRParsingWu(MBartForConditionalGeneration):
    """config wajib: mtl_n_rels, m4w_dep_layers (K), m4w_share_layers (S); opsional mtl_arc_dim/rel_dim/dropout."""

    def __init__(self, config):
        super().__init__(config)
        K = int(config.m4w_dep_layers)
        S = int(config.m4w_share_layers)
        if not (1 <= S <= K <= config.encoder_layers):
            raise ValueError(f"M4w butuh 1 <= S ({S}) <= K ({K}) <= encoder_layers ({config.encoder_layers})")
        self.dep_encoder = DepEncoder(config, K)
        self.dep_fusion = AttentionFusion(config)
        self.dep_head = BiaffineDepHead(
            config.d_model,
            config.mtl_n_rels,
            arc_dim=getattr(config, "mtl_arc_dim", 500),
            rel_dim=getattr(config, "mtl_rel_dim", 100),
            dropout=getattr(config, "mtl_dropout", 0.33),
        )
        self.dep_fusion.reset_identity()
        # dipertahankan supaya Seq2SeqTrainer.compute_loss (yang menyetelnya) tetap jalan; tidak dipakai
        self.mtl_encoder_grad_scale = 1.0

    # ------------------------------------------------------------------ inisialisasi
    @torch.no_grad()
    def m4w_init_from_amr_encoder(self):
        """Encoder dep <- lapis 1..K encoder mBART; fusion -> identitas; head -> init M3/M4."""
        enc = self.model.encoder
        for i, layer in enumerate(self.dep_encoder.layers):
            layer.load_state_dict(enc.layers[i].state_dict())
        # layer_norm akhir: salinan layer_norm akhir encoder mBART (pre-LN, skala keluaran setara)
        self.dep_encoder.layer_norm.load_state_dict(enc.layer_norm.state_dict())
        # attention fusion: init normal(0, init_std) seperti modul HF lain, lalu P = 0
        self.dep_fusion.apply(self._init_weights)
        self.dep_fusion.reset_identity()
        # head: persis seperti M3/M4 (MLP init HF, U nol)
        self.dep_head.apply(self._init_weights)
        self.dep_head.arc_U.zero_()
        self.dep_head.rel_U.zero_()

    # ------------------------------------------------------------------ L_theta
    def theta_loss(self):
        """sum_{l=1..S} ||theta_amr^(l) - theta_dep^(l)||^2 (semua parameter lapis itu, fp32)."""
        S = int(self.config.m4w_share_layers)
        tot = None
        for la, ld in zip(self.model.encoder.layers[:S], self.dep_encoder.layers[:S]):
            for (na, pa), (nd, pd) in zip(la.named_parameters(), ld.named_parameters()):
                assert na == nd
                d = (pa.float() - pd.float()).pow(2).sum()
                tot = d if tot is None else tot + d
        return tot

    # ------------------------------------------------------------------ encoder gabungan
    def _shared_embedding(self, input_ids):
        """Blok embedding encoder mBART (token*scale + posisi -> layernorm_embedding -> dropout), parameter sama."""
        enc = self.model.encoder
        x = enc.embed_tokens(input_ids) * enc.embed_scale + enc.embed_positions(input_ids)
        x = enc.layernorm_embedding(x)
        return nn.functional.dropout(x, p=enc.dropout, training=self.training)

    def m4w_encode(self, input_ids, attention_mask=None, head_mask=None, inputs_embeds=None,
                   output_attentions=None, output_hidden_states=None, want_dep=False):
        if input_ids is None or inputs_embeds is not None:
            raise ValueError("M4w membutuhkan input_ids (inputs_embeds tidak didukung)")
        enc_out = self.model.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            head_mask=head_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        h_a = enc_out.last_hidden_state
        ext = _expand_mask(attention_mask, h_a.dtype) if attention_mask is not None else None
        # gradient checkpointing mengikuti decoder (_set_gradient_checkpointing repo ini hanya
        # menyalakannya di decoder; encoder AMR sendiri tidak di-checkpoint)
        ckpt = self.training and getattr(self.model.decoder, "gradient_checkpointing", False)
        pakai_fusion = getattr(self.config, "m4w_fusion", True)
        h_d = None
        if pakai_fusion or want_dep:
            h_d = self.dep_encoder(self._shared_embedding(input_ids), ext, grad_ckpt=ckpt)
        fused = self.dep_fusion(h_a, h_d, ext) if pakai_fusion else h_a
        return M4wEncoderOutput(
            last_hidden_state=fused,
            hidden_states=enc_out.hidden_states,
            attentions=enc_out.attentions,
            dep_hidden_state=h_d if want_dep else None,
            amr_hidden_state=h_a if want_dep else None,
        )

    def get_encoder(self):
        return _EncoderView(self)

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        decoder_input_ids=None,
        decoder_attention_mask=None,
        head_mask=None,
        decoder_head_mask=None,
        cross_attn_head_mask=None,
        encoder_outputs=None,
        past_key_values=None,
        inputs_embeds=None,
        decoder_inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        dep_heads=None,
        dep_rels=None,
    ):
        want_dep = dep_heads is not None
        if encoder_outputs is None:
            # attention_mask TIDAK dibuat di sini: kolator repo ini tidak mengirim attention_mask saat
            # training, sehingga encoder mBART M1-M4 juga berjalan tanpa mask. M4w mengikuti persis
            # perilaku itu (generate() tetap membuat mask dari token pad, sama seperti M1-M4).
            encoder_outputs = self.m4w_encode(
                input_ids, attention_mask, head_mask=head_mask, inputs_embeds=inputs_embeds,
                output_attentions=output_attentions, output_hidden_states=output_hidden_states,
                want_dep=want_dep,
            )
        elif want_dep:
            raise ValueError("dep_heads diberikan bersama encoder_outputs: jalur ini tidak didukung")
        out = super().forward(
            input_ids=None,
            attention_mask=attention_mask,
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            head_mask=head_mask,
            decoder_head_mask=decoder_head_mask,
            cross_attn_head_mask=cross_attn_head_mask,
            encoder_outputs=encoder_outputs,
            past_key_values=past_key_values,
            inputs_embeds=None,
            decoder_inputs_embeds=decoder_inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True if want_dep else return_dict,
        )
        if not want_dep:
            return out
        dep_loss, dep_stats = self.dep_head(encoder_outputs.dep_hidden_state, dep_heads, dep_rels)
        return Seq2SeqLMOutputWu(**out, dep_loss=dep_loss, dep_stats=dep_stats, theta_loss=self.theta_loss())
