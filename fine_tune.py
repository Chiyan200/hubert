"""
Expected VRAM Usage:
Batch Size	VRAM Usage	Max Audio Length	Suitability for RTX 4070 Super
  8	         ~10.5GB	     30s              Optimal (leaves 1.5GB headroom)
  6	         ~9.2GB	         30s	          Conservative
  4	         ~7.8GB	         30s	          Very safe
"""  
import os
import gc
import librosa
import soundfile as sf
import numpy as np
import torch
import psutil
from tqdm import tqdm
from datasets import Dataset, load_from_disk
from transformers import (
    HubertModel,
    Wav2Vec2FeatureExtractor,
    Trainer,
    TrainingArguments,
    trainer_utils
)
import logging
import warnings
import subprocess
import torch.nn as nn
import shutil
from typing import Optional

# Disable TorchDynamo to avoid compilation issues
os.environ["TORCHDYNAMO_DISABLE"] = "1"

# Check and install required packages
try:
    import packaging
except ImportError:
    subprocess.check_call(["pip", "install", "packaging"])
    import packaging

try:
    import torchaudio
except ImportError:
    subprocess.check_call(["pip", "install", "torchaudio"])
    import torchaudio

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning, module="librosa")
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")

# ===== Configuration =====
MODEL_NAME = "utter-project/mHuBERT-147"
AUDIO_DIR = "./raw_audio"
PROCESSED_DIR = "./processed_audio"
DATASET_CACHE = "./tamil_dataset_cache"
OUTPUT_DIR = "./tamil_mhubert"
CHECKPOINT_DIR = "./checkpoints"
SAMPLE_RATE = 16000
RESUME_TRAINING = True
MAX_AUDIO_LENGTH = 30
MIN_AUDIO_LENGTH = 1.0
BATCH_SIZE = 6  # Conservative for RTX 4070 Super (~9.2GB VRAM)

# Create directories
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(DATASET_CACHE, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Setup logging
logging.basicConfig(
    filename='training.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger()
logger.addHandler(logging.StreamHandler())

# ===== Utility Functions =====
def print_memory_usage():
    ram = psutil.virtual_memory()
    vram = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0
    max_vram = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0
    logger.info(
        f"RAM: {ram.used/1e9:.2f}GB/{ram.total/1e9:.2f}GB | "
        f"VRAM: {vram:.2f}GB/{max_vram:.2f}GB"
    )

def clean_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

# ===== Audio Processing =====
def is_audio_valid(file_path):
    try:
        info = sf.info(file_path)
        duration = info.duration
        return MIN_AUDIO_LENGTH <= duration <= MAX_AUDIO_LENGTH
    except Exception as e:
        logger.error(f"Invalid audio: {file_path} - {str(e)}")
        return False

def process_audio_file(input_path, output_path):
    try:
        y, sr = librosa.load(input_path, sr=SAMPLE_RATE, mono=True, duration=MAX_AUDIO_LENGTH)
        if np.max(np.abs(y)) < 0.01:
            return False  # Silent audio
        
        y = librosa.util.normalize(y)
        y, _ = librosa.effects.trim(y, top_db=25)
        if len(y) / SAMPLE_RATE < MIN_AUDIO_LENGTH:
            return False  # Too short
            
        sf.write(output_path, y, SAMPLE_RATE)
        return True
    except Exception as e:
        logger.error(f"Processing error: {input_path} - {str(e)}")
        return False

def audio_preprocessing():
    processed_count = 0
    valid_files = [f for f in os.listdir(AUDIO_DIR) 
                   if f.lower().endswith(('.wav', '.mp3', '.flac', '.ogg'))
                   and is_audio_valid(os.path.join(AUDIO_DIR, f))]
    
    for file in tqdm(valid_files, desc="Processing Audio"):
        input_path = os.path.join(AUDIO_DIR, file)
        output_path = os.path.join(PROCESSED_DIR, f"processed_{os.path.splitext(file)[0]}.wav")
        
        if not os.path.exists(output_path) or os.path.getmtime(input_path) > os.path.getmtime(output_path):
            if process_audio_file(input_path, output_path):
                processed_count += 1
    
    logger.info(f"Processed: {processed_count} files, Skipped: {len(valid_files) - processed_count}")
    print_memory_usage()

# ===== Dataset Creation =====
def create_cached_dataset():
    cache_path = os.path.join(DATASET_CACHE, "dataset_cache")
    
    if os.path.exists(cache_path):
        logger.info("Loading cached dataset...")
        try:
            return load_from_disk(cache_path)
        except Exception as e:
            logger.error(f"Cache error: {str(e)}")
    
    audio_files = [os.path.join(PROCESSED_DIR, f) 
                   for f in os.listdir(PROCESSED_DIR) 
                   if f.endswith('.wav') and os.path.getsize(os.path.join(PROCESSED_DIR, f)) > 1024]
    
    if not audio_files:
        raise ValueError("No valid audio files!")
    
    logger.info("Pre-loading audio data...")
    audio_data = []
    for file in tqdm(audio_files, desc="Loading Audio"):
        try:
            y, _ = librosa.load(file, sr=SAMPLE_RATE, mono=True)
            audio_data.append({"audio": {"array": y, "sampling_rate": SAMPLE_RATE}})
        except Exception as e:
            logger.error(f"Error loading {file}: {str(e)}")
    
    dataset = Dataset.from_list(audio_data).train_test_split(test_size=0.1, seed=42)
    dataset.save_to_disk(cache_path)
    return dataset

# ===== Data Collator =====
def collate_fn(batch):
    batch = [item for item in batch if len(item["audio"]["array"]) > SAMPLE_RATE * MIN_AUDIO_LENGTH]
    audio_arrays = [item["audio"]["array"] for item in batch]
    
    # Extract features
    inputs = feature_extractor(
        audio_arrays,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
        return_attention_mask=True,
        max_length=int(SAMPLE_RATE * MAX_AUDIO_LENGTH)
    )
    
    # Create masked inputs for contrastive learning
    masked_inputs = inputs["input_values"].clone()
    
    # Create random masks (15% of time steps)
    mask = torch.rand(masked_inputs.shape) < 0.15
    masked_inputs[mask] = 0  # Mask by setting to zero
    
    inputs["masked_inputs"] = masked_inputs
    
    return inputs

# ===== Custom Model =====
class ContrastiveHuBERT(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.hubert = base_model
        self.projection = nn.Sequential(
            nn.Linear(768, 768),
            nn.ReLU(),
            nn.Linear(768, 256)
        )
        self.config = base_model.config
        
    def forward(self, input_values, attention_mask, masked_inputs=None):
        outputs = self.hubert(input_values=input_values, attention_mask=attention_mask)
        orig_features = outputs.last_hidden_state
        orig_projected = self.projection(orig_features)
        
        if masked_inputs is None:
            return orig_projected
        
        masked_outputs = self.hubert(input_values=masked_inputs, attention_mask=attention_mask)
        masked_features = masked_outputs.last_hidden_state
        masked_projected = self.projection(masked_features)
        
        return orig_projected, masked_projected

    def extract_features(self, input_values, attention_mask=None):
        return self.hubert(input_values, attention_mask=attention_mask).last_hidden_state

# ===== Custom Trainer =====
class VRAMMonitorTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.step_count = 0
    
    def compute_loss(self, model, inputs, return_outputs=False):
        # Add logging to debug if this is called during evaluation
        logger.info(f"compute_loss called, training: {model.training}")
        
        # Compute model outputs
        orig_proj, masked_proj = model(
            input_values=inputs["input_values"],
            attention_mask=inputs["attention_mask"],
            masked_inputs=inputs["masked_inputs"]
        )
        # Normalize projections
        orig_proj = nn.functional.normalize(orig_proj, dim=-1)
        masked_proj = nn.functional.normalize(masked_proj, dim=-1)
        # Compute contrastive loss (keep as tensor)
        loss = 1 - torch.mean(torch.cosine_similarity(orig_proj, masked_proj, dim=-1))
        # Log the scalar value for debugging
        if not model.training:
            logger.info(f"Computing eval loss: {loss.item()}")
        # Return tensor loss
        if return_outputs:
            return loss, (orig_proj, masked_proj)
        return loss
    
    def training_step(self, model, inputs):
        if torch.cuda.is_available():
            vram_before = torch.cuda.memory_allocated() / 1e9
        self.step_count += 1
        
        loss = super().training_step(model, inputs)
        
        if self.step_count % 10 == 0 and torch.cuda.is_available():
            vram_after = torch.cuda.memory_allocated() / 1e9
            max_vram = torch.cuda.max_memory_allocated() / 1e9
            batch_size = inputs['input_values'].shape[0]
            
            logger.info(
                f"Step {self.state.global_step} | "
                f"VRAM: {vram_after:.2f}GB (Δ{vram_after-vram_before:+.2f}GB) | "
                f"Peak: {max_vram:.2f}GB | Batch: {batch_size}"
            )
        
        return loss
    
    def evaluation_loop(self, *args, **kwargs):
        self.model.eval()
        return super().evaluation_loop(*args, **kwargs)
    
    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        super()._save(output_dir, state_dict)
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        if self.model.config is not None:
            self.model.config.save_pretrained(output_dir)

# ===== Main Execution =====
if __name__ == "__main__":
    torch._dynamo.config.suppress_errors = True
    
    clean_memory()
    audio_preprocessing()
    
    clean_memory()
    dataset = create_cached_dataset()
    logger.info(f"Dataset: {len(dataset['train'])} train, {len(dataset['test'])} validation")
    
    clean_memory()
    logger.info("Loading model...")
    print_memory_usage()
    
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME)
    
    if RESUME_TRAINING and (last_checkpoint := trainer_utils.get_last_checkpoint(CHECKPOINT_DIR)):
        logger.info(f"Resuming from checkpoint: {last_checkpoint}")
        model_path = os.path.join(last_checkpoint, "pytorch_model.bin")
        if os.path.exists(model_path):
            try:
                base_model = HubertModel.from_pretrained(MODEL_NAME)
                model = ContrastiveHuBERT(base_model)
                model.load_state_dict(torch.load(model_path))
                RESUME_FLAG = last_checkpoint
                logger.info(f"Successfully loaded checkpoint from {model_path}")
            except Exception as e:
                logger.error(f"Error loading checkpoint: {str(e)}")
                logger.info("Starting new training session due to load failure")
                base_model = HubertModel.from_pretrained(MODEL_NAME)
                model = ContrastiveHuBERT(base_model)
                RESUME_FLAG = False
        else:
            logger.info(f"Checkpoint directory found but model file missing: {model_path}. Starting new training.")
            base_model = HubertModel.from_pretrained(MODEL_NAME)
            model = ContrastiveHuBERT(base_model)
            RESUME_FLAG = False
    else:
        logger.info("Starting new training session")
        base_model = HubertModel.from_pretrained(MODEL_NAME)
        model = ContrastiveHuBERT(base_model)
        RESUME_FLAG = False
    
    if torch.cuda.is_available():
        model = model.to("cuda")
        logger.info("Model moved to GPU")
    
    model.hubert.gradient_checkpointing_enable()
    
    model.train()
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print_memory_usage()
    
    training_args = TrainingArguments(
        output_dir=CHECKPOINT_DIR,
        num_train_epochs=60,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=3e-5,
        warmup_ratio=0.1,
        save_steps=100,
        save_total_limit=3,
        eval_steps=250,
        logging_steps=50,
        load_best_model_at_end=False,
        metric_for_best_model="eval_runtime",
        greater_is_better=False,
        fp16=torch.cuda.is_available(),
        report_to="none",
        logging_dir="./logs",
        gradient_accumulation_steps=1,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        evaluation_strategy="steps"
    )
    
    clean_memory()
    logger.info("Initializing trainer...")
    print_memory_usage()
    
    trainer = VRAMMonitorTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        data_collator=collate_fn
    )
    
    try:
        logger.info("Starting training...")
        train_result = trainer.train(resume_from_checkpoint=RESUME_FLAG)
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        logger.info("Saving emergency checkpoint...")
        trainer.save_model(os.path.join(CHECKPOINT_DIR, "emergency"))
        logger.info("Emergency checkpoint saved. Exiting.")
        exit(1)
    except KeyboardInterrupt:
        logger.info("\nTraining interrupted. Saving checkpoint...")
        trainer.save_model(os.path.join(CHECKPOINT_DIR, "interrupted"))
        logger.info(f"Checkpoint saved at step {trainer.state.global_step}")
        exit(0)
    
    # ===== Save Model for RVC Compatibility =====
    logger.info("Saving RVC-compatible model...")
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Save only the base HuBERT model (without projection head)
    base_model = model.hubert
    
    # Save in the expected Hugging Face format
    base_model.save_pretrained(OUTPUT_DIR)
    feature_extractor.save_pretrained(OUTPUT_DIR)
    
    # Add processor files for RVC compatibility
    with open(os.path.join(OUTPUT_DIR, "preprocessor_config.json"), "w") as f:
        f.write(feature_extractor.to_json_string())
    
    # Create special .bin file for RVC
    torch.save(base_model.state_dict(), os.path.join(OUTPUT_DIR, "pytorch_model.bin"))
    
    logger.info(f"RVC-compatible model saved to {OUTPUT_DIR}")

    # ===== Verification for RVC Compatibility =====
    try:
        logger.info("Verifying RVC compatibility...")
        from transformers import HubertModel
        
        # Load the saved model
        rvc_model = HubertModel.from_pretrained(OUTPUT_DIR)
        rvc_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(OUTPUT_DIR)
        
        # Create test input
        test_sample = dataset["test"][0]["audio"]["array"]
        inputs = rvc_feature_extractor(
            test_sample, 
            return_tensors="pt", 
            sampling_rate=SAMPLE_RATE,
            padding=True
        )
        
        if torch.cuda.is_available():
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            rvc_model.to("cuda")
        
        # Check output
        with torch.no_grad():
            outputs = rvc_model(**inputs)
            features = outputs.last_hidden_state
        
        logger.info(f"RVC Feature extraction verified! Shape: {features.shape}")
        logger.info(f"Min: {features.min().item():.4f}, Max: {features.max().item():.4f}, Mean: {features.mean().item():.4f}")
        
        # Additional check for expected output range
        if not (-10.0 < features.mean().item() < 10.0):
            logger.warning("Unexpected feature range - might indicate issues")
        else:
            logger.info("Feature range looks good")
            
    except Exception as e:
        logger.error(f"RVC compatibility check failed: {str(e)}")
        raise RuntimeError("RVC compatibility verification failed") from e

    logger.info("Script finished successfully!")