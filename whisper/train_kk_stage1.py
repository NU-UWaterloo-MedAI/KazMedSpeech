"""Whisper trainer. Stage 1 (Kazakh baseline): Whisper large-v3-turbo finetuned on Kazakh (KSC2)
with capped ru/en rehearsal (retain Russian for kk-ru code-switch + English for foreign/medical
terms). No augmentation. Standard per-language Whisper token selection; wandb logging
(WANDB_MODE=offline works without an account). Launch with torchrun.

The same trainer runs the fine-tuning on KazMedSpeech: point TRAIN_FILE_KK / EVAL_FILE_KK at the
manifests written by scripts/extract_medical_dataset.py (see scripts/launch_medical_v3.sh).

Paths (see "Paths" in the README): manifests of the stage-1 corpora are read from
$STAGE1_MANIFEST_DIR, their relative audio paths resolve under $STAGE1_AUDIO_ROOT, and the capped
ru/en manifests of scripts/make_rehearsal_subsets.py from $KAZMEDSPEECH_ROOT/data/manifests.
"""
import os
import wandb
import torch
import json
import evaluate
from pathlib import Path
import torchaudio
from torch.utils.data import Dataset, ConcatDataset, DataLoader
from transformers import (
    WhisperForConditionalGeneration, 
    WhisperProcessor, 
    WhisperTokenizer, 
    WhisperFeatureExtractor,
    Seq2SeqTrainingArguments, 
    Seq2SeqTrainer,
    EarlyStoppingCallback
)
from torch.nn.parallel import DistributedDataParallel
from dataclasses import dataclass
from typing import Any, Dict, List, Union
from collections import defaultdict

REPO = Path(__file__).resolve().parents[1]                    # repository root (code)
ROOT = os.environ.get("KAZMEDSPEECH_ROOT", str(REPO))         # data, checkpoints and results
STAGE1_MANIFEST_DIR = os.environ.get("STAGE1_MANIFEST_DIR", f"{ROOT}/data/stage1/manifests")
STAGE1_AUDIO_ROOT = os.environ.get("STAGE1_AUDIO_ROOT", f"{ROOT}/data/stage1/audio")


class WhisperMultilingualASRDataset(Dataset):
    """Dataset class for multilingual ASR with Whisper."""
    
    # Language mapping for Whisper
    LANG_MAP = {
        'en': 'english',
        'ru': 'russian',
        'kk': 'kazakh',
        'tr': 'turkish'
    }
    
    def __init__(self, json_file, processor=None, lang=None):
        self.data = []
        self.language = lang if lang else Path(json_file).stem.split('_')[-1]
        
        # Initialize processor if not provided
        if processor is None:
            self.processor = WhisperProcessor.from_pretrained("openai/whisper-large-v3-turbo")
        else:
            self.processor = processor
        
        self._load_data(json_file)

    MAX_LABEL_TOKENS = 448   # Whisper decoder hard cap (max_target_positions)

    def _load_data(self, json_file):
        """Load data from JSON file, dropping utts whose labels exceed the decoder cap."""
        skipped = 0
        self.processor.tokenizer.set_prefix_tokens(language=self.language, task="transcribe")
        with open(json_file, 'r') as f:
            for line in f:
                item = json.loads(line.strip())
                src = item['source']
                text = src.get('text') or ''
                # tokenize only long texts (short ones can't exceed the cap) — keeps
                # the 712k-line KSC2 load fast; medical has dense 30s transcripts
                if len(text) > 250 and \
                        len(self.processor.tokenizer(text=text).input_ids) > self.MAX_LABEL_TOKENS:
                    skipped += 1
                    continue
                self.data.append(src)
        if skipped:
            print(f"  {Path(json_file).name}: skipped {skipped} utts with labels > "
                  f"{self.MAX_LABEL_TOKENS} tokens (Whisper decoder cap)")

    def __len__(self):
        return len(self.data)

    def load_audio(self, audio_path, sampling_rate=16000):
        """Load audio file using torchaudio."""
        speech, sr = torchaudio.load(audio_path)
        return speech

    def __getitem__(self, idx):
        try:
            item = self.data[idx]
            
            # Load and process audio (absolute paths pass through — medical manifests)
            alp = item['audio_local_path']
            audio_path = alp if alp.startswith("/") else os.path.join(STAGE1_AUDIO_ROOT, alp)
            if not os.path.exists(audio_path):
                raise FileNotFoundError(f"Audio file not found: {audio_path}")
            
            audio = self.load_audio(audio_path)
            if audio is None:
                raise ValueError(f"Failed to load audio for index {idx}")
                
            # Process features
            features = self.processor.feature_extractor(
                audio[0],
                sampling_rate=16000
            ).input_features[0]

            text = item['text']

            # Labels must supervise the FULL Whisper prompt:
            #   <|startoftranscript|><|lang|><|transcribe|><|notimestamps|> text <|endoftext|>
            # Without the language token, the lang-ID position gets no gradient; multilingual
            # finetuning then breaks language detection at inference (kk audio decoded as en,
            # repetition loops -> WER >100%). set_prefix_tokens per item is cheap and keeps the
            # shared tokenizer correct when languages interleave in a dataloader worker.
            self.processor.tokenizer.set_prefix_tokens(language=self.language, task="transcribe")
            labels = self.processor.tokenizer(text=text).input_ids

            result = {
                "input_features": features,
                "labels": labels,
                "language": self.language
            }
            return result
        except Exception as e:
            print(f"Error in __getitem__ for index {idx}: {e}")
            return None


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Data collator for speech-to-text tasks with padding."""
    
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        try:
            # Split inputs and labels since they have to be of different lengths and need different padding methods
            # First treat the audio inputs by simply returning torch tensors
            input_features = [{"input_features": feature["input_features"]} for feature in features]
            batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

            # Get the tokenized label sequences
            label_features = [{"input_ids": feature["labels"]} for feature in features]
            # Pad the labels to max length
            labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

            # Replace padding with -100 to ignore loss correctly
            labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

            # Cut the leading <|startoftranscript|>: shift_tokens_right re-adds it as the
            # decoder start token. Without this cut the decoder input carries a DOUBLED
            # <|sot|>, position 0 is trained to predict <|sot|> instead of the language
            # token (language detection never supervised), and the whole target is
            # off-by-one vs the inference prompt — generation WER then degrades with
            # training while teacher-forced loss keeps improving.
            sot = self.processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
            if (labels[:, 0] == sot).all().cpu().item():
                labels = labels[:, 1:]

            batch["labels"] = labels

            return batch
        except Exception as e:
            print(e)
            print(features)


class WhisperTrainer:
    """Main trainer class for Whisper fine-tuning.

    Key settings are env-overridable so multi-phase recipes (phase A: kk-only @ 1e-5
    from base; phase B: kk+ru+en @ 5e-7 from the phase-A checkpoint) are just two
    launch commands — no file edits between phases:

      MODEL_NAME=... LANGS=kk LR=1e-5 EPOCHS=3 OUTPUT_DIR=... RUN_NAME=... torchrun ...
    """

    # Training configuration (env-overridable)
    EPOCHS = int(os.environ.get("EPOCHS", 10))
    BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 20))
    GRADIENT_STEPS = int(os.environ.get("GRADIENT_STEPS", 1))
    LEARNING_RATE = float(os.environ.get("LR", 5e-7))
    LANGS = [l.strip() for l in os.environ.get("LANGS", "kk,ru,en").split(",") if l.strip()]

    # Configuration constants (env-overridable)
    DEFAULT_MODEL_NAME = os.environ.get("MODEL_NAME", "openai/whisper-large-v3-turbo")
    HF_TOKEN = os.environ.get("HF_TOKEN", "")
    WANDB_KEY = os.environ.get("WANDB_KEY", "")
    DATA_DIR = STAGE1_MANIFEST_DIR
    OUTPUT_DIR = os.environ.get(
        "OUTPUT_DIR",
        f"{ROOT}/checkpoints/whisper_kk_stage1_clean_5e-7_5ep")
    WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "medscribe-kk-stage1")
    RUN_NAME = os.environ.get("RUN_NAME", "")  # auto-generated from langs+lr if empty

    # Stage 1: KSC2-only kk + capped ru/en rehearsal; KSC2 dev (not FLEURS)
    _MANIFESTS = f"{ROOT}/data/manifests"
    TRAIN_FILE_OVERRIDE = {
        "ru": f"{_MANIFESTS}/train_asr_ru_cap250h.json",
        "en": f"{_MANIFESTS}/train_asr_en_cap200h.json",
    }
    EVAL_FILE_OVERRIDE = {
        "kk": f"{DATA_DIR}/dev_asr_kk_ksc2.json",   # real KSC2 dev, not FLEURS
    }
    # Stage-2 (medical) etc.: point any language's train/eval file at another manifest
    # via env, e.g. TRAIN_FILE_KK=.../medical/manifests/train.jsonl EVAL_FILE_KK=.../dev.jsonl
    for _l in ("kk", "ru", "en"):
        if os.environ.get(f"TRAIN_FILE_{_l.upper()}"):
            TRAIN_FILE_OVERRIDE[_l] = os.environ[f"TRAIN_FILE_{_l.upper()}"]
        if os.environ.get(f"EVAL_FILE_{_l.upper()}"):
            EVAL_FILE_OVERRIDE[_l] = os.environ[f"EVAL_FILE_{_l.upper()}"]
    
    def __init__(self):
        self.local_rank = int(os.environ.get("LOCAL_RANK", -1))
        self.world_size = int(os.environ.get("WORLD_SIZE", 1))
        self.processor = None
        self.model = None
        self.eval_languages = []  # Track languages in eval dataset
        
    def setup_wandb(self):
        """Initialize Weights & Biases logging."""
        if self.local_rank == 0:
            wandb.login(key=self.WANDB_KEY)

    def initialize_model_and_processor(self, model_name=None):
        """Initialize the Whisper model and processor."""
        if model_name is None:
            model_name = self.DEFAULT_MODEL_NAME
            
        self.processor = WhisperProcessor.from_pretrained(model_name, token=self.HF_TOKEN)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_name, token=self.HF_TOKEN)
        
        # Move model to GPU
        # self.model = self.model.to(self.local_rank)
        
        # Wrap model with DDP
        # if self.world_size > 1:
        #     self.model = DistributedDataParallel(
        #         self.model, 
        #         device_ids=[self.local_rank],
        #         output_device=self.local_rank
        #     )

    def load_datasets(self, languages=None):
        """Load training and evaluation datasets for specified languages."""
        if languages is None:
            languages = self.LANGS
            
        train_datasets = []
        eval_datasets = []
        
        for lang in languages:
            # Training dataset (ru/en -> capped rehearsal subsets; kk -> KSC2 train_asr_kk.json)
            train_file = self.TRAIN_FILE_OVERRIDE.get(lang, f"{self.DATA_DIR}/train_asr_{lang}.json")
            if Path(train_file).exists():
                train_datasets.append(
                    WhisperMultilingualASRDataset(train_file, processor=self.processor, lang=lang)
                )

            # Validation dataset (kk -> KSC2 dev, not FLEURS)
            val_file = self.EVAL_FILE_OVERRIDE.get(lang, f"{self.DATA_DIR}/dev_asr_{lang}.json")
            if Path(val_file).exists():
                dataset = WhisperMultilingualASRDataset(val_file, processor=self.processor, lang=lang)
                eval_datasets.append(dataset)
                self.eval_languages.extend([lang] * len(dataset))  # Track which samples belong to which language

        # Combine datasets
        train_dataset = ConcatDataset(train_datasets)
        eval_dataset = ConcatDataset(eval_datasets)
        
        return train_dataset, eval_dataset, languages

    def calculate_steps_per_epoch(self, train_dataset, train_batch_size, device_count, gradient_accumulation_steps):
        """Calculate the number of training steps per epoch."""
        total_samples = len(train_dataset)
        effective_batch_size = (
            train_batch_size *              # batch size per GPU
            device_count *                  # number of GPUs
            gradient_accumulation_steps     # gradient accumulation
        )
        steps_per_epoch = total_samples // effective_batch_size

        print(f"Total samples: {total_samples}")
        print(f"Effective batch size: {effective_batch_size}")
        print(f"Steps per epoch: {steps_per_epoch}")
        
        return steps_per_epoch

    def compute_metrics(self, pred):
        """Compute evaluation metrics (WER) - overall and per-language."""
        pred_ids = pred.predictions
        label_ids = pred.label_ids

        # Replace -100 with pad token id
        label_ids[label_ids == -100] = self.processor.tokenizer.pad_token_id

        # Decode predictions and labels
        pred_str = self.processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = self.processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        # Compute overall WER
        wer_metric = evaluate.load("wer")
        overall_wer = wer_metric.compute(predictions=pred_str, references=label_str)

        # Compute per-language WER
        metrics = {"wer": overall_wer * 100}

        # Group predictions by language
        lang_predictions = defaultdict(list)
        lang_references = defaultdict(list)

        for i, (p, ref) in enumerate(zip(pred_str, label_str)):
            if i < len(self.eval_languages):
                lang = self.eval_languages[i]
                lang_predictions[lang].append(p)
                lang_references[lang].append(ref)

        # Compute WER for each language
        for lang in sorted(lang_predictions.keys()):
            if lang_predictions[lang]:
                lang_wer = wer_metric.compute(
                    predictions=lang_predictions[lang],
                    references=lang_references[lang]
                )
                metrics[f"wer_{lang}"] = lang_wer * 100

        return metrics

    def create_training_arguments(self, batch_size, gradient_steps, num_steps, epochs):
        """Create training arguments for the Seq2SeqTrainer."""
        return Seq2SeqTrainingArguments(
            output_dir=self.OUTPUT_DIR,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size * 2,
            gradient_accumulation_steps=gradient_steps,
            # gradient_checkpointing=True,
            learning_rate=self.LEARNING_RATE,
            warmup_ratio=0.01,
            max_steps=num_steps,
            # seed=42,                    # Set random seed for reproducibility
            # data_seed=42,
            bf16=True,
            evaluation_strategy="steps",
            eval_steps=num_steps//(epochs*4), 
            save_strategy="steps",
            predict_with_generate=True,
            generation_max_length=448,   # medical refs reach ~330 tokens; 225 truncated eval hyps
            save_steps=num_steps//(epochs*4),
            logging_strategy="steps",
            logging_steps=100,
            load_best_model_at_end=True,
            metric_for_best_model="wer",
            greater_is_better=False,
            dataloader_num_workers=16,
            eval_on_start=True,
            # Distributed training arguments
            ddp_find_unused_parameters=False,
            local_rank=self.local_rank,
            ddp_backend="nccl",
            # WandB arguments
            report_to="wandb" if self.local_rank == 0 else "none",
            run_name=wandb.run.name if self.local_rank == 0 else None,
        )

    def initialize_wandb_run(self, languages, batch_size, gradient_steps, num_steps):
        """Initialize Weights & Biases run with configuration."""
        if self.local_rank == 0:
            run_name = self.RUN_NAME or f"whisper-{'-'.join(languages)}-lr{self.LEARNING_RATE:.0e}"
            wandb.init(
                project=self.WANDB_PROJECT,
                name=run_name,
                config={
                    "model_name": self.DEFAULT_MODEL_NAME,
                    "learning_rate": self.LEARNING_RATE,
                    "batch_size_per_gpu": batch_size,
                    "total_batch_size": batch_size * self.world_size,
                    "grad_accumulation": gradient_steps,
                    "languages": languages,
                    "warmup_steps": 0.01 * num_steps,
                    "max_steps": num_steps,
                    "num_gpus": self.world_size,
                    "stage": "kazakh_clean_kk_ru_en"
                }
            )

    def train(self):
        """Main training function."""
        if self.local_rank <= 0:
            print("=" * 60)
            print("Effective config (override via env: MODEL_NAME, LANGS, LR, "
                  "EPOCHS, BATCH_SIZE, GRADIENT_STEPS, OUTPUT_DIR, WANDB_PROJECT, RUN_NAME)")
            print(f"  MODEL_NAME = {self.DEFAULT_MODEL_NAME}")
            print(f"  LANGS      = {self.LANGS}")
            print(f"  LR         = {self.LEARNING_RATE}")
            print(f"  EPOCHS     = {self.EPOCHS}  BATCH_SIZE = {self.BATCH_SIZE}  "
                  f"GRAD_STEPS = {self.GRADIENT_STEPS}")
            print(f"  OUTPUT_DIR = {self.OUTPUT_DIR}")
            print("=" * 60)

        # Setup
        self.setup_wandb()
        self.initialize_model_and_processor()
        
        # Load datasets
        train_dataset, eval_dataset, languages = self.load_datasets()
        
        # Calculate training steps
        num_steps = self.calculate_steps_per_epoch(
            train_dataset, self.BATCH_SIZE, self.world_size, self.GRADIENT_STEPS
        ) * self.EPOCHS

        # Initialize wandb run
        self.initialize_wandb_run(languages, self.BATCH_SIZE, self.GRADIENT_STEPS, num_steps)

        if self.local_rank == 0:
            print(f"Number of GPUs: {self.world_size}")

        # Create training arguments
        training_args = self.create_training_arguments(self.BATCH_SIZE, self.GRADIENT_STEPS, num_steps, self.EPOCHS)

        # Define trainer
        trainer = Seq2SeqTrainer(
            # model=self.model.module if isinstance(self.model, DistributedDataParallel) else self.model,
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=DataCollatorSpeechSeq2SeqWithPadding(self.processor),
            compute_metrics=self.compute_metrics,
            processing_class=self.processor,
            # callbacks=[
            #     EarlyStoppingCallback(
            #         early_stopping_patience=4,  # Number of evaluation calls with no improvement after which training will be stopped
            #         early_stopping_threshold=0.005  # The threshold for measuring improvement. Smaller is better since WER is being minimized
            #     )
            # ] + ([] if self.local_rank != 0 else [])
            # callbacks=[CustomWandbCallback()] if self.local_rank == 0 else []
        )

        # Train the model
        train_result = trainer.train()

        # Save the model and processor (only on main process)
        if self.local_rank == 0:
            trainer.save_model()
            self.processor.save_pretrained(training_args.output_dir)
            # exact wall time + throughput for the experiment registry / paper table
            with open(os.path.join(training_args.output_dir, "train_metrics.json"), "w") as f:
                json.dump({**train_result.metrics,
                           "best_checkpoint": trainer.state.best_model_checkpoint,
                           "best_metric": trainer.state.best_metric}, f, indent=2)
            print(f"train_runtime: {train_result.metrics.get('train_runtime', 0)/3600:.2f} h")
            wandb.finish()


def train_whisper():
    """Entry point function to maintain compatibility with original code."""
    trainer = WhisperTrainer()
    trainer.train()


if __name__ == "__main__":
    # Login to wandb (only on main process)
    if int(os.environ.get("LOCAL_RANK", -1)) == 0:
        wandb.login()
    
    train_whisper()