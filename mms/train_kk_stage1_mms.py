"""MMS trainer. Stage 1 (Kazakh baseline): finetune facebook/mms-1b-all on KSC2, either its KAZ
ADAPTER only (FINETUNE_MODE=adapter, the default) or the full model (FINETUNE_MODE=full, used for
the Kazakh baseline and the KazMedSpeech fine-tuning; see scripts/launch_medical_v3.sh).

Design of the adapter mode:
  * Starts from the PRETRAINED kaz adapter (base bench: FLEURS kk 14.86 / ksc2dev 28.1
    norm-WER) — no init_adapter_layers(), we adapt, not retrain.
  * Freezes the wav2vec2 body; trains adapter layers + CTC head only (~2% of params).
    rus/eng adapters are separate weights -> no forgetting possible, no rehearsal needed:
    train data = KSC2 ONLY (same shared corpus as the other two models).
  * Labels = shared-normalized text (eval/normalize.py): the kaz CTC vocab is lowercase
    Cyrillic+Latin+digits; orthographic labels would map uppercase to <unk>.
  * Length-grouped batches from manifest durations (no audio loading for lengths).

Launch, env-overridable like the Whisper trainer (paths: see "Paths" in the README):
  LR=3e-4 EPOCHS=1 BATCH_SIZE=8 OUTPUT_DIR=... torchrun --standalone --nproc_per_node=8 \
      train_kk_stage1_mms.py

After training, bench with:
  bench_mms_fleurs.py --checkpoint <OUTPUT_DIR> --slices kk kk_ksc2dev
(the saved checkpoint has the finetuned kaz adapter baked in; ru/en rows are unchanged
by construction — use the base-model numbers for them).
"""
import importlib.util
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np
import torch
import librosa
import wandb
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    Wav2Vec2ForCTC,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)
from transformers.trainer_pt_utils import LengthGroupedSampler

REPO = Path(__file__).resolve().parents[1]                    # repository root (code)
ROOT = os.environ.get("KAZMEDSPEECH_ROOT", str(REPO))         # data, checkpoints and results
STAGE1_MANIFEST_DIR = os.environ.get("STAGE1_MANIFEST_DIR", f"{ROOT}/data/stage1/manifests")
STAGE1_AUDIO_ROOT = os.environ.get("STAGE1_AUDIO_ROOT", f"{ROOT}/data/stage1/audio")
STAGE1_AUDIO_ROOT_ALT = os.environ.get("STAGE1_AUDIO_ROOT_ALT", "")   # optional second copy of the audio tree


def load_normalizer():
    spec = importlib.util.spec_from_file_location("kk_normalize", REPO / "eval" / "normalize.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.normalize_kk, mod.NORMALIZER_VERSION


NORMALIZE_KK, NORM_VER = load_normalizer()


class KSC2CTCDataset(Dataset):
    """Whisper-format JSONL manifest(s) ({source:{audio_local_path,text,duration}}) -> CTC items.

    Accepts several manifests (kk + capped ru/en rehearsal): all labels flow through the
    resident kaz vocab, which contains full Russian Cyrillic + Latin a-z + digits, so
    multilingual training needs no adapter/head switching. `allowed_chars` drops the few
    utts whose text falls outside the vocab (e.g. French accents in the en set — <unk>).
    """

    AUDIO_ROOT = STAGE1_AUDIO_ROOT.rstrip("/") + "/"

    def __init__(self, json_files, processor, min_dur=1.0, max_dur=30.0, allowed_chars=None):
        self.processor = processor
        self.items, self.durations = [], []
        if isinstance(json_files, (str, Path)):
            json_files = [json_files]
        for json_file in json_files:
            n0, skipped, oov = len(self.items), 0, 0
            with open(json_file, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    s = json.loads(line)["source"]
                    try:
                        dur = float(s.get("duration") or 0)
                    except (TypeError, ValueError):
                        dur = 0.0
                    text = NORMALIZE_KK(s.get("text") or "")
                    if not text or not (min_dur <= dur <= max_dur):
                        skipped += 1
                        continue
                    # CTC feasibility: ~50 frames/s after the CNN; a label longer than
                    # ~90% of the frame budget cannot be aligned (inf loss). One token
                    # per char (spaces included) in the MMS char vocab.
                    if len(text) > dur * 45:
                        skipped += 1
                        continue
                    if allowed_chars is not None and any(
                            c not in allowed_chars for c in text if c != " "):
                        oov += 1
                        continue
                    self.items.append((s["audio_local_path"], text))
                    self.durations.append(dur)
            print(f"  {Path(json_file).name}: {len(self.items) - n0} utts "
                  f"({sum(self.durations[n0:])/3600:.1f} h), skipped={skipped}, oov_chars={oov}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        try:
            alp, text = self.items[idx]
            if alp.startswith("/"):                     # absolute (medical manifests)
                path = alp
            else:
                path = self.AUDIO_ROOT + alp
                if not os.path.exists(path) and STAGE1_AUDIO_ROOT_ALT:
                    path = os.path.join(STAGE1_AUDIO_ROOT_ALT, alp)
            audio, _ = librosa.load(path, sr=16000, mono=True)
            input_values = self.processor(
                audio, sampling_rate=16000).input_values[0]
            labels = self.processor.tokenizer(text).input_ids
            return {"input_values": input_values, "labels": labels}
        except Exception as e:
            print(f"Error in __getitem__ idx={idx}: {e}")
            return None


@dataclass
class DataCollatorCTCWithPadding:
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], np.ndarray]]]) -> Dict[str, torch.Tensor]:
        features = [f for f in features if f is not None]
        batch = self.processor.feature_extractor.pad(
            [{"input_values": f["input_values"]} for f in features], return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(
            [{"input_ids": f["labels"]} for f in features], return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100)
        batch["labels"] = labels
        return batch


class MMSTrainer(Trainer):
    """Trainer with length-grouped batching driven by manifest durations.

    Both samplers get lengths explicitly — the default implementation tries to infer
    them from an 'input_ids' key (our items carry 'input_values'), which would either
    crash (eval) or load every audio file just to measure it (train).
    """

    def _get_train_sampler(self):
        if not getattr(self.args, "group_by_length", False):
            return super()._get_train_sampler()
        return LengthGroupedSampler(
            self.args.train_batch_size * self.args.gradient_accumulation_steps,
            dataset=self.train_dataset,
            lengths=[int(d * 1000) for d in self.train_dataset.durations],
        )

    def _get_eval_sampler(self, eval_dataset):
        if not getattr(self.args, "group_by_length", False):
            return super()._get_eval_sampler(eval_dataset)
        return LengthGroupedSampler(
            self.args.eval_batch_size,
            dataset=eval_dataset,
            lengths=[int(d * 1000) for d in eval_dataset.durations],
        )


def main():
    # ── env-overridable config ────────────────────────────────────────────
    MODEL_NAME = os.environ.get("MODEL_NAME", "facebook/mms-1b-all")
    # adapter = kaz adapter + CTC head only (2.3M, preserves other languages)
    # full    = everything except the CNN feature extractor (standard wav2vec2 recipe;
    #           body drifts -> other languages' adapters go stale, kk-specialist model)
    FINETUNE_MODE = os.environ.get("FINETUNE_MODE", "adapter")
    assert FINETUNE_MODE in ("adapter", "full"), f"bad FINETUNE_MODE={FINETUNE_MODE}"
    LR = float(os.environ.get("LR", 3e-4 if FINETUNE_MODE == "adapter" else 5e-5))
    EPOCHS = float(os.environ.get("EPOCHS", 1))
    BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 8))
    GRADIENT_STEPS = int(os.environ.get("GRADIENT_STEPS", 1))
    MIN_DUR = float(os.environ.get("MIN_DUR", 1.0))
    MAX_DUR = float(os.environ.get("MAX_DUR", 30.0))
    GC = os.environ.get("GRADIENT_CHECKPOINTING", "0") == "1"
    # eval/save cadence: 1000 fits the 11k-48k-step Stage-1 runs; medical-sized runs
    # (~1.7k steps at 3 ep) need ~100-200 or checkpoint selection is essentially blind
    EVAL_STEPS = int(os.environ.get("EVAL_STEPS", 1000))
    OUTPUT_DIR = os.environ.get(
        "OUTPUT_DIR",
        f"{ROOT}/checkpoints/mms_kaz_{FINETUNE_MODE}_stage1")
    RUN_NAME = os.environ.get("RUN_NAME", f"mms-kaz-{FINETUNE_MODE}-lr{LR:.0e}")
    WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "medscribe-kk-stage1")
    DATA_DIR = STAGE1_MANIFEST_DIR
    MANIFESTS = f"{ROOT}/data/manifests"
    # adapter mode: kk only (rehearsal pointless — other adapters preserve ru/en).
    # full mode: kk + capped ru/en (the SAME files Whisper trained on) through the kaz
    # head/vocab — mirrors the other models' anti-forgetting mix; keeps embedded
    # ru/en (code-switch) alive while the body specializes.
    _default_train = f"{DATA_DIR}/train_asr_kk.json" if FINETUNE_MODE == "adapter" else (
        f"{DATA_DIR}/train_asr_kk.json,"
        f"{MANIFESTS}/train_asr_ru_cap250h.json,"
        f"{MANIFESTS}/train_asr_en_cap200h.json")
    TRAIN_MANIFEST = os.environ.get("TRAIN_MANIFEST", _default_train)
    EVAL_MANIFEST = os.environ.get("EVAL_MANIFEST", f"{DATA_DIR}/dev_asr_kk_ksc2.json")

    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if local_rank <= 0:
        print("=" * 64)
        print("MMS Stage-1 (env: FINETUNE_MODE MODEL_NAME LR EPOCHS BATCH_SIZE "
              "GRADIENT_STEPS MIN_DUR MAX_DUR GRADIENT_CHECKPOINTING OUTPUT_DIR RUN_NAME)")
        print(f"  MODE={FINETUNE_MODE}  MODEL={MODEL_NAME}  LR={LR}  EPOCHS={EPOCHS}  "
              f"BS={BATCH_SIZE}x{GRADIENT_STEPS}  dur=[{MIN_DUR},{MAX_DUR}]s  gc={GC}")
        print(f"  OUTPUT_DIR={OUTPUT_DIR}  normalizer={NORM_VER}")
        print("=" * 64)

    # ── model: pretrained kaz adapter, freeze body, train adapter+head ────
    # Local checkpoint dirs (e.g. Stage-1 output as init for Stage-2) already have the
    # kaz head/vocab baked in and carry NO per-language adapter files — passing
    # target_lang would trigger a doomed load_adapter() call. Hub model needs it.
    if os.path.isdir(MODEL_NAME):
        processor = AutoProcessor.from_pretrained(MODEL_NAME)
        model = Wav2Vec2ForCTC.from_pretrained(MODEL_NAME)
    else:
        processor = AutoProcessor.from_pretrained(MODEL_NAME, target_lang="kaz")
        model = Wav2Vec2ForCTC.from_pretrained(
            MODEL_NAME, target_lang="kaz", ignore_mismatched_sizes=True)
    # LayerDrop randomly skips encoder layers in training -> the skipped layers'
    # adapters get no grad that step -> DDP (find_unused_parameters=False) errors.
    # The body is frozen anyway, so layerdrop buys nothing here — disable it.
    model.config.layerdrop = 0.0
    # CTC returns inf when label_len > frame_count (misaligned short-audio/long-text
    # utts) -> nan grads poison the weights within ~100 steps. Zero those losses.
    model.config.ctc_zero_infinity = True
    if FINETUNE_MODE == "adapter":
        model.freeze_base_model()                   # freezes wav2vec2 (adapters included)
        for p in model._get_adapters().values():    # re-enable adapter layers
            p.requires_grad = True
    else:  # full: standard wav2vec2 recipe — only the CNN feature extractor stays frozen
        model.freeze_feature_encoder()
    if GC:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    if local_rank <= 0:
        print(f"trainable params: {n_train/1e6:.1f}M / {n_total/1e6:.0f}M "
              f"({100*n_train/n_total:.2f}%) — adapter + CTC head")

    # single-char tokens of the resident kaz vocab -> drop utts it cannot spell
    allowed_chars = {t for t in processor.tokenizer.get_vocab() if len(t) == 1}
    train_ds = KSC2CTCDataset([m.strip() for m in TRAIN_MANIFEST.split(",") if m.strip()],
                              processor, MIN_DUR, MAX_DUR, allowed_chars)
    eval_ds = KSC2CTCDataset(EVAL_MANIFEST, processor, MIN_DUR, MAX_DUR, allowed_chars)

    # ── metrics: WER/CER in the shared-normalized space ────────────────────
    import evaluate
    wer_metric = evaluate.load("wer")
    cer_metric = evaluate.load("cer")

    def preprocess_logits_for_metrics(logits, labels):
        return torch.argmax(logits, dim=-1)

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_str = processor.batch_decode(pred_ids)
        label_str = processor.batch_decode(label_ids, group_tokens=False)
        pred_str = [NORMALIZE_KK(s) for s in pred_str]
        label_str = [NORMALIZE_KK(s) for s in label_str]
        return {
            "wer": wer_metric.compute(predictions=pred_str, references=label_str) * 100,
            "cer": cer_metric.compute(predictions=pred_str, references=label_str) * 100,
        }

    steps_per_epoch = max(1, len(train_ds) // (BATCH_SIZE * max(1, torch.cuda.device_count()) * GRADIENT_STEPS))
    if local_rank <= 0:
        print(f"steps/epoch ≈ {steps_per_epoch}")

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE * 2,
        gradient_accumulation_steps=GRADIENT_STEPS,
        num_train_epochs=EPOCHS,
        learning_rate=LR,
        warmup_steps=500,
        bf16=True,
        group_by_length=True,
        evaluation_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=EVAL_STEPS,
        save_total_limit=3,
        logging_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        dataloader_num_workers=8,
        eval_on_start=True,
        ddp_find_unused_parameters=False,
        report_to="wandb" if local_rank <= 0 else "none",
        run_name=RUN_NAME,
    )

    if local_rank <= 0:
        wandb.init(project=WANDB_PROJECT, name=RUN_NAME, config={
            "model": MODEL_NAME, "lr": LR, "epochs": EPOCHS,
            "batch_size": BATCH_SIZE, "grad_acc": GRADIENT_STEPS,
            "trainable_params_M": round(n_train / 1e6, 1),
            "stage": "mms_kaz_adapter_ksc2", "normalizer": NORM_VER,
        })

    trainer = MMSTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DataCollatorCTCWithPadding(processor),
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=4)],
    )
    train_result = trainer.train()

    if local_rank <= 0:
        trainer.save_model()
        processor.save_pretrained(OUTPUT_DIR)
        # exact wall time + throughput for the experiment registry / paper table
        with open(os.path.join(OUTPUT_DIR, "train_metrics.json"), "w") as f:
            json.dump({**train_result.metrics,
                       "best_checkpoint": trainer.state.best_model_checkpoint,
                       "best_metric": trainer.state.best_metric}, f, indent=2)
        print(f"train_runtime: {train_result.metrics.get('train_runtime', 0)/3600:.2f} h")
        wandb.finish()


if __name__ == "__main__":
    if int(os.environ.get("LOCAL_RANK", -1)) <= 0:
        wandb.login()
    main()
