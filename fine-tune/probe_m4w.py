# coding: utf-8
"""Probe M4w sebelum training (Kaggle T4, ~3-5 menit). Dua uji pada checkpoint ASLI:

  A. IDENTITAS LANGKAH 0 (fp32): setelah inisialisasi M4w, logits dan generate (beam 5) pada
     kalimat dev nyata harus SAMA PERSIS dengan mBART pralatih. Kalau gagal, ada yang salah di
     inisialisasi -> jangan training.
  B. MEMORI KASUS TERBURUK (fp16 + gradient checkpointing, seperti train_m1.sh): batch 5,
     sumber 400 token, target 1024 token, label dependensi penuh, 2 langkah AdamW lengkap.
     Ini batas atas memori training (padding dinamis membuat batch nyata <= ini). Batas aman
     T4: puncak teralokasi < ~13,5 GiB (kartu 14,56 GiB; sisanya fragmentasi + konteks CUDA).

pemakaian (dari fine-tune/):
  python probe_m4w.py --model ../models/mbart-concat-pretrained --labels ../ds/<train>/dep_labels.json \
      --dev ../ds/amrbart-id-concat-val/dev.jsonl --dep-layers 8 --share-layers 3
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("IS_CONCAT", "True")
import torch
from transformers import AutoConfig

from model_interface.tokenization_bart import AMRBartTokenizer
from model_interface.modeling_bart import MBartForConditionalGeneration
from model_interface.modeling_m4w import MBartForAMRParsingWu, M4W_PREFIXES

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--labels", required=True)
ap.add_argument("--dev", required=True)
ap.add_argument("--dep-layers", type=int, default=8)
ap.add_argument("--share-layers", type=int, default=3)
ap.add_argument("--n-kalimat", type=int, default=3)
ap.add_argument("--src-len", type=int, default=400)
ap.add_argument("--tgt-len", type=int, default=1024)
ap.add_argument("--batch", type=int, default=5)
ap.add_argument("--head-lr", type=float, default=1e-4)
ap.add_argument("--fusion", type=int, choices=(0, 1), default=1, help="0 = M4w-share")
ap.add_argument("--loss-form", choices=("dinamis", "statis"), default="dinamis", help="statis = M4w-statis")
ap.add_argument("--skip-identitas", action="store_true")
ap.add_argument("--skip-memori", action="store_true")
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
n_rels = len(json.load(open(a.labels))["labels"])
tok = AMRBartTokenizer.from_pretrained(a.model)
cfg = AutoConfig.from_pretrained(a.model)
cfg.mtl_n_rels, cfg.mtl_arc_dim, cfg.mtl_rel_dim, cfg.mtl_dropout = n_rels, 500, 100, 0.33
cfg.m4w, cfg.m4w_dep_layers, cfg.m4w_share_layers = True, a.dep_layers, a.share_layers
cfg.m4w_fusion = bool(a.fusion)
print(f"[probe] varian: fusion {'ya' if a.fusion else 'TIDAK (M4w-share)'}, loss {a.loss_form}")

t0 = time.time()
wu, info = MBartForAMRParsingWu.from_pretrained(a.model, config=cfg, output_loading_info=True)
wu.resize_token_embeddings(len(tok))
hilang = [k for k in info["missing_keys"] if k.startswith(M4W_PREFIXES)]
assert hilang, "checkpoint sudah berisi bobot M4w -- probe ini untuk titik awal mbart-concat-pretrained"
wu.m4w_init_from_amr_encoder()
n_all = sum(p.numel() for p in wu.parameters())
n_dep = sum(p.numel() for p in wu.dep_encoder.parameters())
n_fus = sum(p.numel() for p in wu.dep_fusion.parameters())
n_head = sum(p.numel() for p in wu.dep_head.parameters())
print(f"[probe] parameter total {n_all/1e6:.1f} jt = mBART {(n_all-n_dep-n_fus-n_head)/1e6:.1f} + encoder dep "
      f"{n_dep/1e6:.1f} ({a.dep_layers} lapis) + fusion {n_fus/1e6:.1f} + head {n_head/1e6:.1f}")
gb_bobot = n_all * 4 / 2**30
print(f"[probe] perkiraan ukuran: bobot fp32 {gb_bobot:.2f} GB; satu checkpoint (bobot + AdamW) ~{3*gb_bobot:.1f} GB; "
      f"save_total_limit 2 + bobot terbaik ~{7*gb_bobot:.1f} GB dari batas 20 GB /kaggle/working")
ok = True

# ------------------------------------------------------------------ A. identitas langkah 0
if not a.skip_identitas:
    base = MBartForConditionalGeneration.from_pretrained(a.model)
    base.resize_token_embeddings(len(tok))
    base.to(dev).eval()
    wu.to(dev).eval()
    rows = [json.loads(l) for _, l in zip(range(a.n_kalimat), open(a.dev))]
    ids = []
    for r in rows:
        x = tok("id_ID " + r["id"] + " en_XX " + r["en"], max_length=400, truncation=True)["input_ids"]
        ids.append(x[:397] + [tok.amr_bos_token_id, tok.mask_token_id, tok.amr_eos_token_id])
    T = max(map(len, ids))
    inp = torch.full((len(ids), T), tok.pad_token_id, dtype=torch.long)
    for i, x in enumerate(ids):
        inp[i, :len(x)] = torch.tensor(x)
    inp = inp.to(dev)
    dec = torch.full((len(ids), 8), tok.amr_bos_token_id, dtype=torch.long, device=dev)
    with torch.no_grad():
        d_logit = (base(input_ids=inp, decoder_input_ids=dec).logits
                   - wu(input_ids=inp, decoder_input_ids=dec).logits).abs().max().item()
        gk = dict(num_beams=5, max_length=256, decoder_start_token_id=tok.amr_bos_token_id,
                  eos_token_id=tok.amr_eos_token_id, no_repeat_ngram_size=0, min_length=0, use_cache=True)
        g_b = base.generate(inp, **gk)
        g_w = wu.generate(inp, **gk)
    same_gen = g_b.shape == g_w.shape and torch.equal(g_b, g_w)
    lolos = d_logit == 0.0 and same_gen
    ok &= lolos
    print(f"[probe A] identitas langkah 0 (fp32, {len(ids)} kalimat dev): |Δlogits| maks {d_logit:.2e}, "
          f"generate beam 5 identik: {same_gen} -> {'LULUS' if lolos else 'GAGAL'}")
    print("          contoh prediksi:", tok.decode(g_w[0], skip_special_tokens=False)[:160].replace("\n", " "))
    del base
    if dev == "cuda":
        torch.cuda.empty_cache()

# ------------------------------------------------------------------ B. memori kasus terburuk
if not a.skip_memori:
    wu.to(dev).train()
    wu.gradient_checkpointing_enable()
    wu.config.use_cache = False
    head_prefix = ("dep_head.", "dep_fusion.")
    no_decay = ["bias", "LayerNorm.weight"]
    groups = []
    for is_head in (False, True):
        for nd in (False, True):
            ps = [p for n, p in wu.named_parameters() if n.startswith(head_prefix) == is_head
                  and any(x in n for x in no_decay) == nd]
            groups.append({"params": ps, "weight_decay": 0.0 if nd else 0.01, "lr": a.head_lr if is_head else 1e-6})
    opt = torch.optim.AdamW(groups, lr=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
    B, S_, T_ = a.batch, a.src_len, a.tgt_len
    g = torch.Generator().manual_seed(0)
    V = len(tok)
    inp = torch.randint(10, V - 10, (B, S_), generator=g)
    lab = torch.randint(10, V - 10, (B, T_), generator=g)
    dec_in = torch.cat([torch.full((B, 1), tok.amr_bos_token_id), lab[:, :-1]], dim=1)
    heads = torch.full((B, S_), -100, dtype=torch.long)
    heads[:, 2:S_ - 3] = torch.arange(1, S_ - 4).unsqueeze(0)   # rantai kepala i -> i-1
    heads[:, 1] = 2                                              # posisi 1 ikut jadi kandidat kepala
    rels = torch.randint(0, n_rels, (B, S_), generator=g)
    inp, lab, dec_in, heads, rels = (t.to(dev) for t in (inp, lab, dec_in, heads, rels))
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    dt = []
    for step in range(2):
        t1 = time.time()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
            o = wu(input_ids=inp, decoder_input_ids=dec_in, dep_heads=heads, dep_rels=rels)
            lp = torch.log_softmax(o.logits.float(), dim=-1)
            l_amr = -lp.gather(-1, lab.unsqueeze(-1)).mean()
            loss = l_amr + 0.01 * (o.dep_loss if a.loss_form == "statis" else o.dep_loss.pow(2)) + 0.01 * o.theta_loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if dev == "cuda":
            torch.cuda.synchronize()
        dt.append(time.time() - t1)
        print(f"[probe B] langkah {step+1}: loss {loss.item():.3f} (L_dep {o.dep_loss.item():.3f}, "
              f"L_theta {o.theta_loss.item():.2e})  {dt[-1]:.1f} dtk")
    if dev == "cuda":
        puncak = torch.cuda.max_memory_allocated() / 2**30
        rsv = torch.cuda.max_memory_reserved() / 2**30
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        lolos = puncak < 13.5 and rsv < total - 0.3
        ok &= lolos
        print(f"[probe B] memori kasus terburuk (batch {B}, src {S_}, tgt {T_}, fp16, grad ckpt): puncak teralokasi "
              f"{puncak:.2f} GiB, tercadang {rsv:.2f} GiB dari {total:.2f} GiB -> {'LULUS' if lolos else 'GAGAL (risiko OOM)'}")
    else:
        print("[probe B] (CPU: memori GPU tidak diukur)")

print(f"\n[probe] selesai {time.time()-t0:.0f} dtk -> {'SEMUA LULUS' if ok else 'ADA YANG GAGAL -- jangan training'}")
sys.exit(0 if ok else 1)
