# coding: utf-8
"""Konfigurasi MTL dependency parsing (M3/M4), dibaca dari environment.

Pola yang sama dengan IS_CONCAT: tanpa MTL=1 seluruh jalur M1/M2 tidak tersentuh.

    MTL=1                 aktifkan tugas bantu dependency parsing
    MTL_LAMBDA=0.5        bobot L_dep pada loss gabungan  L = L_amr + lambda * L_dep
    MTL_LAMBDA_WARMUP=2000  jumlah step optimizer untuk menaikkan gradien L_dep yang MASUK
                          KE ENCODER secara linear 0 -> 1. Head sendiri selalu menerima
                          gradien penuh (lambda * dL_dep) sejak step 0.
    MTL_HEAD_LR=1e-4      learning rate parameter head (param group terpisah)
    MTL_ARC_DIM=500  MTL_REL_DIM=100  MTL_DROPOUT=0.33   ukuran head biaffine
    MTL_DEP_FILE          default: <folder train>/train.dep.jsonl
    MTL_DEP_LABELS        default: <folder train>/dep_labels.json

    MTL_MODE=scaffold     (default) M3/M4/M4b: head di encoder bersama, L = L_amr + lambda*L_dep
    MTL_MODE=wu           M4w (Wu dkk. 2021): encoder dependensi terpisah + soft sharing + attention
                          fusion, L = L_amr + lambda*L_dep^2 + MTL_LAMBDA_THETA*L_theta.
                          Pada mode ini MTL_LAMBDA = lambda_d (Wu: 0.01) dan MTL_LAMBDA_WARMUP wajib 0.
    M4W_DEP_LAYERS=8      K, jumlah lapis encoder dependensi (Wu: transformer 8 lapis)
    M4W_SHARE_LAYERS=3    S, lapis bawah yang diikat soft ke encoder AMR (Wu §4.2: 3)
    MTL_LAMBDA_THETA=0.01 bobot L_theta (Wu: 0.01)
"""
import os
import json


def mtl_enabled():
    return os.environ.get("MTL", "0") == "1"


def get_mtl_config(train_file=None):
    if not mtl_enabled():
        return None
    base = os.path.dirname(train_file) if train_file else "."
    cfg = {
        "enabled": True,
        "lambda": float(os.environ.get("MTL_LAMBDA", "0.5")),
        "lambda_warmup": int(os.environ.get("MTL_LAMBDA_WARMUP", "2000")),
        "head_lr": float(os.environ.get("MTL_HEAD_LR", "1e-4")),
        "arc_dim": int(os.environ.get("MTL_ARC_DIM", "500")),
        "rel_dim": int(os.environ.get("MTL_REL_DIM", "100")),
        "dropout": float(os.environ.get("MTL_DROPOUT", "0.33")),
        "dep_file": os.environ.get("MTL_DEP_FILE", os.path.join(base, "train.dep.jsonl")),
        "label_file": os.environ.get("MTL_DEP_LABELS", os.path.join(base, "dep_labels.json")),
    }
    mode = os.environ.get("MTL_MODE", "scaffold")
    if mode not in ("scaffold", "wu"):
        raise ValueError(f"MTL_MODE harus 'scaffold' atau 'wu', bukan {mode!r}")
    if mode == "wu":
        cfg["mode"] = "wu"
        cfg["dep_layers"] = int(os.environ.get("M4W_DEP_LAYERS", "8"))
        cfg["share_layers"] = int(os.environ.get("M4W_SHARE_LAYERS", "3"))
        cfg["lambda_theta"] = float(os.environ.get("MTL_LAMBDA_THETA", "0.01"))
        if cfg["lambda_warmup"] != 0:
            raise ValueError("MTL_MODE=wu: set MTL_LAMBDA_WARMUP=0 (loss dinamis Wu tidak memakai warm-up; "
                             f"sekarang {cfg['lambda_warmup']})")
    with open(cfg["label_file"], encoding="utf-8") as f:
        cfg["labels"] = json.load(f)["labels"]
    cfg["n_rels"] = len(cfg["labels"])
    return cfg
