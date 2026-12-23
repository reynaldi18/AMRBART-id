# coding=utf-8

import os
import re
import sys
from textwrap import indent
import json
import nltk  # Here to have a nice missing dependency error message early on
import torch
import penman
import logging
import datasets
import transformers
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from datasets import load_dataset, load_metric, load_from_disk
from model_interface.modeling_bart import MBartForConditionalGeneration as BartForConditionalGeneration
from model_interface.tokenization_bart import AMRBartTokenizer
from common.options import DataTrainingArguments, ModelArguments, Seq2SeqTrainingArguments
from common.utils import smart_emb_init, calculate_smatch
from common.mtl_config import get_mtl_config, cek_resume_wu
from filelock import FileLock
from transformers import (
    AutoConfig,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    BartTokenizer,
    HfArgumentParser,
    MBart50Tokenizer,
    MBart50TokenizerFast,
    MBartTokenizer,
    MBartTokenizerFast,
    set_seed,
    EarlyStoppingCallback,
)
from transformers.trainer_utils import get_last_checkpoint
from transformers.utils import check_min_version, is_offline_mode, send_example_telemetry
from transformers.utils.versions import require_version
from seq2seq_trainer import Seq2SeqTrainer

# Will error if the minimal version of Transformers is not installed. Remove at your own risks.
# check_min_version("4.21.0.dev0")

os.environ["TOKENIZERS_PARALLELISM"] = "false"

require_version(
    "datasets>=1.8.0", "To fix: pip install -r examples/pytorch/summarization/requirements.txt"
)

logger = logging.getLogger(__name__)

try:
    nltk.data.find("tokenizers/punkt")
except (LookupError, OSError):
    if is_offline_mode():
        raise LookupError(
            "Offline mode: run this script without TRANSFORMERS_OFFLINE first to download nltk data files"
        )
    with FileLock(".lock") as lock:
        nltk.download("punkt", quiet=True)

# A list of all multilingual tokenizer which require lang attribute.
MULTILINGUAL_TOKENIZERS = [
    MBartTokenizer,
    MBartTokenizerFast,
    MBart50Tokenizer,
    MBart50TokenizerFast,
]


def main():
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, Seq2SeqTrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        # If we pass only one argument to the script and it's the path to a json file,
        # let's parse it to get our arguments.
        model_args, data_args, training_args = parser.parse_json_file(
            json_file=os.path.abspath(sys.argv[1])
        )
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    assert training_args.task in ("amr2text", "text2amr"), f"Invalid task name:{training_args.task}, should be in ['amr2text', 'text2amr')"
    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    # Log on each process the small summary:
    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}"
        + f"distributed training: {bool(training_args.local_rank != -1)}, 16-bits training: {training_args.fp16}"
    )
    logger.info(f"Training/evaluation parameters {training_args}")

    # Detecting last checkpoint.
    last_checkpoint = None
    if (
        os.path.isdir(training_args.output_dir)
        and training_args.do_train
        and not training_args.overwrite_output_dir
    ):
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
        if last_checkpoint is None and len(os.listdir(training_args.output_dir)) > 1:
            raise ValueError(
                f"Output directory ({training_args.output_dir}) already exists and is not empty. "
                "Use --overwrite_output_dir to overcome."
            )
        elif last_checkpoint is not None and training_args.resume_from_checkpoint is None:
            logger.info(
                f"Checkpoint detected, resuming training at {last_checkpoint}. To avoid this behavior, change "
                "the `--output_dir` or add `--overwrite_output_dir` to train from scratch."
            )

    # Set seed before initializing model.
    set_seed(training_args.seed)

    config = AutoConfig.from_pretrained(
        model_args.config_name if model_args.config_name else model_args.model_name_or_path,
        cache_dir=model_args.cache_dir,
        revision=model_args.model_revision,
        use_auth_token=True if model_args.use_auth_token else None,
    )

    tokenizer = AMRBartTokenizer.from_pretrained(
        model_args.tokenizer_name if model_args.tokenizer_name else model_args.model_name_or_path,
        cache_dir=model_args.cache_dir,
        use_fast=model_args.use_fast_tokenizer,
        revision=model_args.model_revision,
        use_auth_token=True if model_args.use_auth_token else None,
    )

    # ---- MTL (M3/M4): kelas model dengan head dependensi; tanpa MTL=1 jalur ini tidak aktif ----
    mtl = get_mtl_config(data_args.train_file) if training_args.do_train else None
    ModelClass = BartForConditionalGeneration
    if mtl is not None:
        from model_interface.modeling_mtl import MBartForAMRParsingMTL
        if training_args.label_smoothing_factor <= 0:
            raise ValueError("MTL hanya diimplementasikan di jalur label smoothing (train_m1.sh memakai 0.1)")
        ModelClass = MBartForAMRParsingMTL
        if getattr(config, "m4w", False) and mtl.get("mode") != "wu":
            raise ValueError("config model berisi m4w=true, tapi MTL_MODE bukan 'wu'")
        config.mtl_n_rels = mtl["n_rels"]
        config.mtl_arc_dim = mtl["arc_dim"]
        config.mtl_rel_dim = mtl["rel_dim"]
        config.mtl_dropout = mtl["dropout"]
        if mtl.get("mode") == "wu":
            from model_interface.modeling_m4w import MBartForAMRParsingWu
            ModelClass = MBartForAMRParsingWu
            config.m4w = True
            config.m4w_dep_layers = mtl["dep_layers"]
            config.m4w_share_layers = mtl["share_layers"]
            config.m4w_fusion = mtl["fusion"]
            if last_checkpoint is not None:
                cek_resume_wu(mtl, os.path.join(training_args.output_dir, "mtl_config.json"))
            print(f"[M4w] aktif (Wu dkk. 2021): encoder dependensi {mtl['dep_layers']} lapis, "
                  f"{mtl['share_layers']} lapis bawah diikat soft, "
                  f"{'attention fusion' if mtl['fusion'] else 'TANPA attention fusion (M4w-share)'}, "
                  f"L = L_amr + {mtl['lambda']}*L_dep{'^2' if mtl['loss_form'] == 'dinamis' else ' (statis)'} + {mtl['lambda_theta']}*L_theta, "
                  f"lr head/fusion {mtl['head_lr']}, {mtl['n_rels']} label")
        else:
            print(f"[MTL] aktif: lambda {mtl['lambda']}, warm-up {mtl['lambda_warmup']} step, "
                  f"lr head {mtl['head_lr']}, {mtl['n_rels']} label")
    elif getattr(config, "m4w", False):
        if training_args.do_train:
            raise ValueError("config model berisi m4w=true tapi MTL tidak aktif -- training M4w butuh MTL=1 MTL_MODE=wu")
        # evaluasi/prediksi checkpoint M4w: encoder dependensi + fusion ikut dipakai saat inferensi
        from model_interface.modeling_m4w import MBartForAMRParsingWu
        ModelClass = MBartForAMRParsingWu
        print(f"[M4w] evaluasi memakai kelas M4w (dari config): encoder dependensi "
              f"{config.m4w_dep_layers} lapis + "
              + ("attention fusion" if getattr(config, "m4w_fusion", True)
                 else "TANPA fusion (M4w-share: encoder dependensi tidak dihitung saat inferensi)"))

    is_m4w = getattr(config, "m4w", False)
    model = ModelClass.from_pretrained(
        model_args.model_name_or_path,
        from_tf=bool(".ckpt" in model_args.model_name_or_path),
        config=config,
        cache_dir=model_args.cache_dir,
        revision=model_args.model_revision,
        use_auth_token=True if model_args.use_auth_token else None,
        **({"output_loading_info": True} if is_m4w else {}),
    )
    if is_m4w:
        from model_interface.modeling_m4w import M4W_PREFIXES
        model, load_info = model
        milik = {k for k in model.state_dict() if k.startswith(M4W_PREFIXES)}
        hilang = {k for k in load_info["missing_keys"] if k.startswith(M4W_PREFIXES)}
        if hilang and hilang != milik:
            raise ValueError(f"checkpoint memuat SEBAGIAN bobot M4w ({len(milik) - len(hilang)} dari {len(milik)}) "
                             f"-- contoh yang hilang: {sorted(hilang)[:5]}")
        if hilang:
            if not training_args.do_train:
                raise ValueError(f"{model_args.model_name_or_path} tidak berisi bobot M4w -- bukan checkpoint M4w terlatih")
            model.m4w_init_from_amr_encoder()
            print(f"[M4w] modul baru diinisialisasi: encoder dependensi <- lapis 1..{config.m4w_dep_layers} "
                  f"encoder mBART, fusion = identitas, head = init M3/M4 (sesi resume menimpanya dari checkpoint)")
        else:
            print(f"[M4w] bobot M4w dimuat dari checkpoint ({len(milik)} tensor)")

    model.resize_token_embeddings(len(tokenizer))

    # config dec_start_token, max_pos_embeddings
    if model.config.decoder_start_token_id is None and isinstance(
        tokenizer, (MBartTokenizer, MBartTokenizerFast)
    ):
        if isinstance(tokenizer, MBartTokenizer):
            model.config.decoder_start_token_id = tokenizer.lang_code_to_id[data_args.lang]
        else:
            model.config.decoder_start_token_id = tokenizer.convert_tokens_to_ids(data_args.lang)

    if model.config.decoder_start_token_id is None:
        raise ValueError("Make sure that `config.decoder_start_token_id` is correctly defined")

    if (
        hasattr(model.config, "max_position_embeddings")
        and model.config.max_position_embeddings < data_args.max_source_length
    ):
        if model_args.resize_position_embeddings is None:
            logger.warning(
                "Increasing the model's number of position embedding vectors from"
                f" {model.config.max_position_embeddings} to {data_args.max_source_length}."
            )
            model.resize_position_embeddings(data_args.max_source_length)
        elif model_args.resize_position_embeddings:
            model.resize_position_embeddings(data_args.max_source_length)
        else:
            raise ValueError(
                f"`--max_source_length` is set to {data_args.max_source_length}, but the model only has"
                f" {model.config.max_position_embeddings} position encodings. Consider either reducing"
                f" `--max_source_length` to {model.config.max_position_embeddings} or to automatically resize the"
                " model's position encodings by passing `--resize_position_embeddings`."
            )

    if training_args.do_train and training_args.smart_init and training_args.resume_from_checkpoint is None and last_checkpoint is None:
        smart_emb_init(tokenizer, model)

    if training_args.label_smoothing_factor > 0 and not hasattr(
        model, "prepare_decoder_input_ids_from_labels"
    ):
        logger.warning(
            "label_smoothing is enabled but the `prepare_decoder_input_ids_from_labels` method is not defined for"
            f"`{model.__class__.__name__}`. This will lead to loss being calculated twice and will take up more memory"
        )
    
    if bool(os.environ.get("IS_CONCAT", "False") == "True"):
        from data_interface_concat.dataset import AMR2TextDataSet, AMRParsingDataSet, DataCollatorForAMR2Text, DataCollatorForAMRParsing
    else:
        from data_interface.dataset import AMR2TextDataSet, AMRParsingDataSet, DataCollatorForAMR2Text, DataCollatorForAMRParsing

    DataSetCate = AMR2TextDataSet if training_args.task == "amr2text" else AMRParsingDataSet
    raw_datasets = DataSetCate(tokenizer, data_args, model_args)

    column_names = raw_datasets.datasets["train"].column_names
    # kolom per split: pada MTL hanya train yang punya `dep_w` (pada M1/M2 isinya sama persis)
    split_columns = {k: raw_datasets.datasets[k].column_names for k in raw_datasets.datasets}

    if training_args.do_train:
        if "train" not in raw_datasets.datasets:
            raise ValueError("--do_train requires a train dataset")
        train_dataset = raw_datasets.datasets["train"]
        if data_args.max_train_samples is not None:
            max_train_samples = min(len(train_dataset), data_args.max_train_samples)
            train_dataset = train_dataset.select(range(max_train_samples))

        if data_args.overwrite_cache or not os.path.exists(data_args.data_cache_dir + "/train"):
            with training_args.main_process_first(desc="train dataset map pre-processing"):
                train_dataset = train_dataset.map(
                    raw_datasets.create_tokenize_function("train"),
                    batched=True,
                    num_proc=data_args.preprocessing_num_workers,
                    remove_columns=split_columns["train"],
                    load_from_cache_file=not data_args.overwrite_cache,
                    desc="Running tokenizer on train dataset",
                )
                print("Saving cached train data ...")
                train_dataset.save_to_disk(data_args.data_cache_dir + "/train")
        else:
            train_dataset = load_from_disk(data_args.data_cache_dir + "/train", keep_in_memory=True)
        # cache train harus cocok dengan mode: MTL wajib punya dep_heads, baseline wajib tidak
        has_dep = "dep_heads" in train_dataset.column_names
        if has_dep != (mtl is not None):
            raise ValueError(
                f"Cache train {data_args.data_cache_dir}/train {'BERISI' if has_dep else 'TIDAK berisi'} "
                f"label dependensi, tapi MTL={'1' if mtl is not None else '0'}. Hapus cache itu atau "
                "periksa variabel MTL.")
        if mtl is not None:
            st = getattr(raw_datasets, "dep_stats", {})
            if st:
                print("[MTL] statistik perataan:", json.dumps(st))
                with open(os.path.join(training_args.output_dir, "dep_align_stats.json"), "w") as f:
                    json.dump(st, f, indent=1)
            with open(os.path.join(training_args.output_dir, "mtl_config.json"), "w") as f:
                json.dump({k: v for k, v in mtl.items() if k != "labels"}, f, indent=1)

    if training_args.do_eval:
        max_target_length = data_args.val_max_target_length
        if "validation" not in raw_datasets.datasets:
            raise ValueError("--do_eval requires a validation dataset")
        eval_dataset = raw_datasets.datasets["validation"]
        if data_args.max_eval_samples is not None:
            max_eval_samples = min(len(eval_dataset), data_args.max_eval_samples)
            eval_dataset = eval_dataset.select(range(max_eval_samples))
        if data_args.overwrite_cache or not os.path.exists(data_args.data_cache_dir + "/valid"):
            with training_args.main_process_first(desc="validation dataset map pre-processing"):
                eval_dataset = eval_dataset.map(
                    raw_datasets.create_tokenize_function("valid"),
                    batched=True,
                    num_proc=data_args.preprocessing_num_workers,
                    remove_columns=split_columns["validation"],
                    load_from_cache_file=not data_args.overwrite_cache,
                    desc="Running tokenizer on validation dataset",
                )
                print("Saving cached validation data ...")
                eval_dataset.save_to_disk(data_args.data_cache_dir + "/valid")
        else:
            eval_dataset = load_from_disk(data_args.data_cache_dir + "/valid", keep_in_memory=True)

    if training_args.do_predict:
        max_target_length = data_args.val_max_target_length
        if "test" not in raw_datasets.datasets:
            raise ValueError("--do_predict requires a test dataset")
        predict_dataset = raw_datasets.datasets["test"]
        if data_args.max_predict_samples is not None:
            max_predict_samples = min(len(predict_dataset), data_args.max_predict_samples)
            predict_dataset = predict_dataset.select(range(max_predict_samples))
        if data_args.overwrite_cache or not os.path.exists(data_args.data_cache_dir + "/test"):
            with training_args.main_process_first(desc="prediction dataset map pre-processing"):
                predict_dataset = predict_dataset.map(
                    raw_datasets.create_tokenize_function("test"),
                    batched=True,
                    num_proc=data_args.preprocessing_num_workers,
                    remove_columns=split_columns["test"],
                    load_from_cache_file=not data_args.overwrite_cache,
                    desc="Running tokenizer on prediction dataset",
                )
                print("Saving cached test data ...")
                predict_dataset.save_to_disk(data_args.data_cache_dir + "/test")
        else:
            predict_dataset = load_from_disk(data_args.data_cache_dir + "/test", keep_in_memory=True)

    with open(os.path.join(training_args.output_dir, "trim_counts.json"), "w") as f:
        json.dump(raw_datasets.trim_counts, f)

    # label_pad_token_id = -100 if data_args.ignore_pad_token_for_loss else tokenizer.pad_token_id
    label_pad_token_id = tokenizer.pad_token_id

    DataCollatorCate = DataCollatorForAMR2Text if training_args.task == "amr2text" else DataCollatorForAMRParsing
    data_collator = DataCollatorCate(
        tokenizer,
        label_pad_token_id=label_pad_token_id,
        pad_to_multiple_of=8 if training_args.fp16 else None,
    )

    metric = load_metric(path="metric/sacrebleu.py") if training_args.task == "amr2text" else None

    def compute_metrics_parsing(eval_preds, global_step=0, prefix="val"):
        prefix = "test" if prefix == "predict" else "val"
        preds, labels, inputs = eval_preds
        # print("inputs:", inputs)
        # print("Pred", preds)
        # print("labels", labels)
        if isinstance(preds, tuple):
            preds = preds[0]

        inputs = np.where(inputs != -100, inputs, tokenizer.pad_token_id)
        decoded_inputs = tokenizer.batch_decode(inputs, skip_special_tokens=True)
        # print("decoded_inputs")
        # print(decoded_inputs)
        # if data_args.ignore_pad_token_for_loss:
        #     # Replace -100 in the labels as we can't decode them.
        #     labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        # decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        os.makedirs(training_args.output_dir + "/val_outputs/", exist_ok=True)

        # gen_graphs = tokenizer.batch_decode(preds, skip_special_tokens=True)
        # debug_output = f"{training_args.output_dir}/val_outputs/{prefix}_nodes_{global_step}.json"

        # with open(debug_output, 'w', encoding='utf-8') as fout:
        #     json.dump(gen_graphs, fout, indent=4)

        graphs = []
        for idx in range(len(preds)):
            graphs_same_source = []
            graphs.append(graphs_same_source)
            ith_pred = preds[idx]
            ith_pred[0] = tokenizer.bos_token_id
            ith_pred = [
                tokenizer.eos_token_id if itm == tokenizer.amr_eos_token_id else itm
                for itm in ith_pred if itm != tokenizer.pad_token_id
            ]

            graph, status, (lin, backr) = tokenizer.decode_amr(
                ith_pred, restore_name_ops=False, prefix=prefix
            )
            graph.status = status
            graph.nodes = lin
            graph.backreferences = backr
            graph.tokens = ith_pred
            graphs_same_source.append(graph)

        graphs_same_source[:] = tuple(
            zip(*sorted(enumerate(graphs_same_source), key=lambda x: (x[1].status.value, x[0])))
        )[1]
        idx = 0
        assert len(graphs) == len(decoded_inputs), f"inconsistent lenths {len(graphs)} vs {len(decoded_inputs)}"
        for gps, snt in zip(graphs, decoded_inputs):
            # print(gps, src)
            # exit()
            for gp in gps:
                # metadata = gg.metadata.copy()
                metadata = {}
                metadata["id"] = str(idx)
                metadata["annotator"] = "bart-amr"
                # metadata["date"] = str(datetime.datetime.now())
                metadata["snt"] = snt.replace("<AMR>", '').replace("</AMR>", '').strip()
                if "save-date" in metadata:
                    del metadata["save-date"]
                gp.metadata = metadata
                idx += 1

        # print("Before Penman Encoding")
        pieces = [penman.encode(g[0]) for g in graphs]
        output_prediction_file = f"{training_args.output_dir}/val_outputs/{prefix}_generated_predictions_{global_step}.txt"
        # write predictions and targets for later rouge evaluation.
        with open(output_prediction_file, "w") as p_writer:
            p_writer.write("\n\n".join(pieces))

        try:
            smatch_score = calculate_smatch(
                data_args.data_dir + f"/../{prefix}-gold.amr", output_prediction_file
            )
        except BaseException as e:
            print('An exception occurred on calculating smatch')
            print(e)
            smatch_score = {"smatch": -42.0}

        result = {"smatch":smatch_score["smatch"]}
        prediction_lens = [np.count_nonzero(pred != tokenizer.pad_token_id) for pred in preds]
        result["gen_len"] = np.mean(prediction_lens)
        result = {k: round(v, 4) for k, v in result.items()}
        return result

    def compute_metrics_generation(eval_preds, global_step=0, prefix="val"):
        prefix = "test" if prefix == "predict" else "val"
        preds, labels, inputs = eval_preds
        # print("inputs:", inputs)
        # print("Pred", preds)
        # print("labels", labels)
        if isinstance(preds, tuple):
            preds = preds[0]

        def postprocess_text(preds, labels):
            preds = [pred.strip() for pred in preds]
            labels = [[label.strip()] for label in labels]           # sacrebleu uses multi reference setting
            return preds, labels

        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        if data_args.ignore_pad_token_for_loss:
            # Replace -100 in the labels as we can't decode them.
            labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        # Some simple post-processing
        decoded_preds, decoded_labels = postprocess_text(decoded_preds, decoded_labels)

        result = metric.compute(
            predictions=decoded_preds, references=decoded_labels, lowercase=True
        )
        print(result)
        result = {"bleu": result["score"]}
        os.makedirs(training_args.output_dir + "/val_outputs/", exist_ok=True)
        output_prediction_file = f"{training_args.output_dir}/val_outputs/{prefix}_generated_predictions_{global_step}.txt"
        with open(output_prediction_file, "w") as p_writer:
            p_writer.write("\n".join(decoded_preds) + "\n")

        prediction_lens = [np.count_nonzero(pred != tokenizer.pad_token_id) for pred in preds]
        result["gen_len"] = np.mean(prediction_lens)
        result = {k: round(v, 4) for k, v in result.items()}
        return result

    es_callback = EarlyStoppingCallback(early_stopping_patience=training_args.early_stopping)
    training_args.max_target_length = data_args.max_target_length

    compute_metrics = compute_metrics_generation if training_args.task == "amr2text" else compute_metrics_parsing
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset if training_args.do_train else None,
        eval_dataset=eval_dataset if training_args.do_eval else None,
        tokenizer=tokenizer,
        data_collator=data_collator,
        callbacks=[es_callback],
        compute_metrics=compute_metrics if training_args.predict_with_generate else None,
        mtl=mtl,
    )

    # Training
    if training_args.do_train:
        checkpoint = None
        if training_args.resume_from_checkpoint is not None:
            checkpoint = training_args.resume_from_checkpoint
        elif last_checkpoint is not None:
            checkpoint = last_checkpoint

        train_result = trainer.train(resume_from_checkpoint=checkpoint)
        trainer.save_model()  # Saves the tokenizer too for easy upload

        metrics = train_result.metrics
        max_train_samples = (
            data_args.max_train_samples
            if data_args.max_train_samples is not None
            else len(train_dataset)
        )
        metrics["train_samples"] = min(max_train_samples, len(train_dataset))

        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        trainer.save_state()

    # Evaluation
    results = {}
    max_length = (
        training_args.generation_max_length
        if training_args.generation_max_length is not None
        else data_args.val_max_target_length
    )

    num_beams = (
        data_args.num_beams
        if data_args.num_beams is not None
        else training_args.generation_num_beams
    )

    if training_args.do_eval:

        logger.info("*** Evaluate ***")
        metrics = trainer.evaluate(
            max_length=max_length, num_beams=num_beams, metric_key_prefix="eval"
        )
        max_eval_samples = (
            data_args.max_eval_samples
            if data_args.max_eval_samples is not None
            else len(eval_dataset)
        )
        metrics["eval_samples"] = min(max_eval_samples, len(eval_dataset))

        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    if training_args.do_predict:
        logger.info("*** Predict ***")

        predict_results = trainer.predict(
            predict_dataset, metric_key_prefix="predict", max_length=max_length, num_beams=num_beams
        )
        metrics = predict_results.metrics
        max_predict_samples = (
            data_args.max_predict_samples
            if data_args.max_predict_samples is not None
            else len(predict_dataset)
        )
        metrics["predict_samples"] = min(max_predict_samples, len(predict_dataset))

        trainer.log_metrics("predict", metrics)
        trainer.save_metrics("predict", metrics)

        if trainer.is_world_process_zero():
            if training_args.predict_with_generate:
                predictions = tokenizer.batch_decode(
                    predict_results.predictions,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                output_prediction_file = os.path.join(
                    training_args.output_dir, "generated_predictions.txt"
                )
                with open(output_prediction_file, "w") as writer:
                    writer.write("\n".join(predictions))
    return results


def _mp_fn(index):
    # For xla_spawn (TPUs)
    main()


if __name__ == "__main__":
    import time

    start = time.time()
    main()
    end = time.time()

    print("START:", start)
    print("END:", end)
    print("ELAPSED:", end-start)
