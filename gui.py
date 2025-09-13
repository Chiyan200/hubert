import os
import gc
import json
import gradio as gr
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
    trainer_utils,
    EarlyStoppingCallback  # Added for early stopping
)
import logging
import warnings
import torch.nn as nn
import shutil
from typing import Optional, Dict, List, Tuple
from datetime import datetime
import threading
import time
import argparse
import torchaudio  # Added for faster audio loading

# Disable warnings and TorchDynamo
os.environ["TORCHDYNAMO_DISABLE"] = "1"
warnings.filterwarnings("ignore")
torch._dynamo.config.suppress_errors = True

# ===== Configuration =====
MODEL_NAME = "utter-project/mHuBERT-147"
PROJECTS_DIR = "./projects"
SAMPLE_RATE = 16000
MAX_AUDIO_LENGTH = 30
MIN_AUDIO_LENGTH = 1.0
CHUNK_LENGTH = 10  # Added: Split long audio into chunks for faster processing

# Global variables for training state
training_thread = None
stop_training = False
training_status = {"status": "idle", "progress": "", "logs": []}

# Create projects directory
os.makedirs(PROJECTS_DIR, exist_ok=True)

# ===== Project Management =====
class ProjectManager:
    @staticmethod
    def create_project(project_name: str, uploaded_files: List[str] = None) -> str:
        """Create a new project directory structure and copy uploaded audio files"""
         
        if not project_name or not project_name.strip():
            return "❌ Project name cannot be empty!"
        
        if uploaded_files is None or len(uploaded_files) == 0:
            return f"❌ Project '{project_name}'   No audio files uploaded;"

        project_name = project_name.strip().replace(" ", "_")
        project_path = os.path.join(PROJECTS_DIR, project_name)
        
        if os.path.exists(project_path):
            return f"❌ Project '{project_name}' already exists!"
        
        # Create project structure
        os.makedirs(os.path.join(project_path, "raw_audio"), exist_ok=True)
        os.makedirs(os.path.join(project_path, "processed_audio"), exist_ok=True)
        os.makedirs(os.path.join(project_path, "dataset_cache"), exist_ok=True)
        os.makedirs(os.path.join(project_path, "checkpoints"), exist_ok=True)
        os.makedirs(os.path.join(project_path, "output"), exist_ok=True)
        os.makedirs(os.path.join(project_path, "logs"), exist_ok=True)
        
        # Copy uploaded files if any
        uploaded_count = 0
        if uploaded_files:
            raw_audio_dir = os.path.join(project_path, "raw_audio")
            for file_path in uploaded_files:
                if file_path:
                    file_name = os.path.basename(file_path)
                    dest_path = os.path.join(raw_audio_dir, file_name)
                    shutil.copy(file_path, dest_path)
                    uploaded_count += 1
         
        # Create project config
        config = {
            "name": project_name,
            "created": datetime.now().isoformat(),
            "model_name": MODEL_NAME,
            "sample_rate": SAMPLE_RATE,
            "max_audio_length": MAX_AUDIO_LENGTH,
            "min_audio_length": MIN_AUDIO_LENGTH,
            "batch_size": 8,  # Increased default for speed
            "learning_rate": 3e-5,
            "epochs": 30,  # Reduced default epochs for faster training
            "last_trained": None,
            "total_steps": 0,
            "status": "created"
        }
        
        with open(os.path.join(project_path, "config.json"), "w") as f:
            json.dump(config, f, indent=2)
        
        if uploaded_count > 0:
            return f"✅ Project '{project_name}' created successfully! Uploaded {uploaded_count} audio files to raw_audio folder."
        
    
    @staticmethod
    def get_projects() -> List[str]:
        """Get list of available projects"""
        projects = []
        if os.path.exists(PROJECTS_DIR):
            for item in os.listdir(PROJECTS_DIR):
                project_path = os.path.join(PROJECTS_DIR, item)
                if os.path.isdir(project_path) and os.path.exists(os.path.join(project_path, "config.json")):
                    projects.append(item)
        return sorted(projects)
    
    @staticmethod
    def get_all_dropdown_updates():
        """Get updated dropdown choices for all project dropdowns"""
        projects = ProjectManager.get_projects()
        update = gr.update(choices=projects, value=projects[0] if projects else None)
        return [update] * 3  # For all 3 dropdowns
    
    @staticmethod
    def get_project_info(project_name: str) -> Dict:
        """Get project information"""
        if not project_name:
            return {}
        
        project_path = os.path.join(PROJECTS_DIR, project_name)
        config_path = os.path.join(project_path, "config.json")
        
        if not os.path.exists(config_path):
            return {}
        
        with open(config_path, "r") as f:
            config = json.load(f)
        
        # Add runtime info
        raw_audio_path = os.path.join(project_path, "raw_audio")
        processed_audio_path = os.path.join(project_path, "processed_audio")
        checkpoints_path = os.path.join(project_path, "checkpoints")
        
        audio_files = len([f for f in os.listdir(raw_audio_path) 
                          if f.lower().endswith(('.wav', '.mp3', '.flac', '.ogg'))]) if os.path.exists(raw_audio_path) else 0
        processed_files = len([f for f in os.listdir(processed_audio_path) 
                              if f.endswith('.wav')]) if os.path.exists(processed_audio_path) else 0
        
        checkpoints = []
        if os.path.exists(checkpoints_path):
            for item in os.listdir(checkpoints_path):
                item_path = os.path.join(checkpoints_path, item)
                if os.path.isdir(item_path) and os.path.exists(os.path.join(item_path, "trainer_state.json")):
                    checkpoints.append(item)
        
        config.update({
            "audio_files": audio_files,
            "processed_files": processed_files,
            "checkpoints": sorted(checkpoints),
            "has_dataset_cache": os.path.exists(os.path.join(project_path, "dataset_cache", "dataset_cache")),
            "project_path": project_path
        })
        
        return config

# ===== Training Components =====
def print_memory_usage():
    ram = psutil.virtual_memory()
    vram = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0
    max_vram = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0
    return f"RAM: {ram.used/1e9:.2f}GB/{ram.total/1e9:.2f}GB | VRAM: {vram:.2f}GB/{max_vram:.2f}GB"

def clean_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

def is_audio_valid(file_path):
    try:
        info = sf.info(file_path)
        duration = info.duration
        return MIN_AUDIO_LENGTH <= duration <= MAX_AUDIO_LENGTH
    except:
        return False

def process_audio_file(input_path, output_dir):
    try:
        # Use torchaudio for faster loading
        waveform, sr = torchaudio.load(input_path)
        waveform = waveform.mean(dim=0) if waveform.shape[0] > 1 else waveform[0]  # To mono
        if sr != SAMPLE_RATE:
            resampler = torchaudio.transforms.Resample(sr, SAMPLE_RATE)
            waveform = resampler(waveform)
        
        duration = waveform.shape[0] / SAMPLE_RATE
        if duration < MIN_AUDIO_LENGTH or duration > MAX_AUDIO_LENGTH:
            return 0
        
        waveform = waveform / torch.max(torch.abs(waveform))  # Normalize
        # Trim silence (approximate with threshold)
        non_silent = torch.abs(waveform) > 0.01
        start = non_silent.nonzero(as_tuple=False)[0].item()
        end = non_silent.nonzero(as_tuple=False)[-1].item()
        waveform = waveform[start:end]
        
        if waveform.shape[0] / SAMPLE_RATE < MIN_AUDIO_LENGTH:
            return 0
        
        # Chunk into smaller segments for faster training
        chunk_samples = int(CHUNK_LENGTH * SAMPLE_RATE)
        num_chunks = max(1, waveform.shape[0] // chunk_samples)
        processed_count = 0
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        
        for i in range(num_chunks):
            chunk = waveform[i*chunk_samples:(i+1)*chunk_samples]
            output_path = os.path.join(output_dir, f"processed_{base_name}_chunk{i}.wav")
            torchaudio.save(output_path, chunk.unsqueeze(0), SAMPLE_RATE)
            processed_count += 1
        
        # Handle remainder as last chunk
        if waveform.shape[0] % chunk_samples > SAMPLE_RATE * MIN_AUDIO_LENGTH:
            chunk = waveform[num_chunks*chunk_samples:]
            output_path = os.path.join(output_dir, f"processed_{base_name}_chunk{num_chunks}.wav")
            torchaudio.save(output_path, chunk.unsqueeze(0), SAMPLE_RATE)
            processed_count += 1
        
        return processed_count
    except:
        return 0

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

class VRAMMonitorTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.step_count = 0
    
    def compute_loss(self, model, inputs, return_outputs=False):
        orig_proj, masked_proj = model(
            input_values=inputs["input_values"],
            attention_mask=inputs["attention_mask"],
            masked_inputs=inputs["masked_inputs"]
        )
        
        orig_proj = nn.functional.normalize(orig_proj, dim=-1)
        masked_proj = nn.functional.normalize(masked_proj, dim=-1)
        loss = 1 - torch.mean(torch.cosine_similarity(orig_proj, masked_proj, dim=-1))
        
        if return_outputs:
            return loss, (orig_proj, masked_proj)
        return loss
    
    def training_step(self, model, inputs):
        global stop_training
        if stop_training:
            raise KeyboardInterrupt("Training stopped by user")
            
        self.step_count += 1
        loss = super().training_step(model, inputs)
        
        if self.step_count % 10 == 0:
            memory_info = print_memory_usage()
            step_info = f"Step {self.state.global_step} | Loss: {loss:.4f} | {memory_info}"
            training_status["progress"] = step_info
            training_status["logs"].append(step_info)
            if len(training_status["logs"]) > 100:
                training_status["logs"] = training_status["logs"][-50:]
        
        return loss

def collate_fn(feature_extractor):
    def _collate_fn(batch):
        batch = [item for item in batch if len(item["audio"]["array"]) > SAMPLE_RATE * MIN_AUDIO_LENGTH]
        audio_arrays = [item["audio"]["array"] for item in batch]
        
        inputs = feature_extractor(
            audio_arrays,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True,
            max_length=int(SAMPLE_RATE * MAX_AUDIO_LENGTH)
        )
        
        masked_inputs = inputs["input_values"].clone()
        # Move to device for faster masking (if GPU)
        if torch.cuda.is_available():
            masked_inputs = masked_inputs.cuda()
        mask = torch.rand(masked_inputs.shape, device=masked_inputs.device) < 0.15
        masked_inputs[mask] = 0
        inputs["masked_inputs"] = masked_inputs
        
        return inputs
    return _collate_fn

# ===== Training Functions =====
def preprocess_audio(project_name, progress: gr.Progress = None):
    global training_status
    project_info = ProjectManager.get_project_info(project_name)
    if not project_info:
        return "❌ Project not found!", gr.update()
    
    raw_audio_dir = os.path.join(project_info["project_path"], "raw_audio")
    processed_dir = os.path.join(project_info["project_path"], "processed_audio")
    
    if not os.path.exists(raw_audio_dir) or not os.listdir(raw_audio_dir):
        return "❌ No audio files found in raw_audio directory!", gr.update()
    
    training_status = {"status": "preprocessing", "progress": "Starting preprocessing...", "logs": ["Starting audio preprocessing..."]}
    
    valid_files = [f for f in os.listdir(raw_audio_dir) 
                   if f.lower().endswith(('.wav', '.mp3', '.flac', '.ogg'))
                   and is_audio_valid(os.path.join(raw_audio_dir, f))]
    
    total_files = len(valid_files)
    if total_files == 0:
        training_status["status"] = "idle"
        return "❌ No valid audio files found!", gr.update()
    
    processed_count = 0
    
    # Pick correct progress iterator
    iterator = (
        progress.tqdm(valid_files, desc="Processing audio")
        if progress
        else tqdm(valid_files, desc="Processing audio", unit="file")
    )
    
    for i, file in enumerate(iterator):
        input_path = os.path.join(raw_audio_dir, file)
        chunks_processed = process_audio_file(input_path, processed_dir)
        processed_count += chunks_processed
        
        progress_info = f"Processing: {i+1}/{total_files} files ({processed_count} chunks)"
        training_status["progress"] = progress_info
        training_status["logs"].append(f"Processed: {file} into {chunks_processed} chunks")
    
    result = f"✅ Preprocessing complete! Processed {processed_count} chunks from {total_files} files"
    training_status["status"] = "idle"
    training_status["progress"] = result
    return result, gr.update()


def start_training_thread(project_name, batch_size, learning_rate, epochs, resume_training):
    global training_thread, stop_training, training_status
    
    if training_thread and training_thread.is_alive():
        return "❌ Training already in progress!", gr.update()
    
    # Reset training state
    stop_training = False
    training_status = {"status": "starting", "progress": "Initializing training...", "logs": ["Training started..."]}
    
    def train():
        try:
            project_info = ProjectManager.get_project_info(project_name)
            if not project_info:
                training_status["status"] = "error"
                training_status["progress"] = "❌ Project not found!"
                return
            
            project_path = project_info["project_path"]
            processed_dir = os.path.join(project_path, "processed_audio")
            dataset_cache = os.path.join(project_path, "dataset_cache")
            checkpoint_dir = os.path.join(project_path, "checkpoints")
            output_dir = os.path.join(project_path, "output")
            
            # Check for processed audio
            if not os.path.exists(processed_dir) or not os.listdir(processed_dir):
                training_status["status"] = "error"
                training_status["progress"] = "❌ No processed audio files found! Run preprocessing first."
                return
            
            training_status["progress"] = "Loading dataset..."
            
            # Create or load dataset
            cache_path = os.path.join(dataset_cache, "dataset_cache")
            if os.path.exists(cache_path):
                dataset = load_from_disk(cache_path)
                training_status["logs"].append("Loaded cached dataset")
            else:
                # Create dataset with torchaudio for speed
                audio_files = [os.path.join(processed_dir, f) 
                               for f in os.listdir(processed_dir) 
                               if f.endswith('.wav')]
                
                audio_data = []
                for file in tqdm(audio_files, desc="Loading audio for dataset"):
                    try:
                        waveform, sr = torchaudio.load(file)
                        waveform = waveform.mean(dim=0) if waveform.shape[0] > 1 else waveform[0]
                        audio_data.append({"audio": {"array": waveform.numpy(), "sampling_rate": SAMPLE_RATE}})
                    except:
                        continue
                
                if not audio_data:
                    training_status["status"] = "error"
                    training_status["progress"] = "❌ No valid audio data found!"
                    return
                
                dataset = Dataset.from_list(audio_data).train_test_split(test_size=0.1, seed=42)
                dataset.save_to_disk(cache_path)
                training_status["logs"].append(f"Created dataset with {len(audio_data)} samples")
            
            training_status["progress"] = "Loading model..."
            
            # Load model
            feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME)
            
            # Check for resume
            resume_from = None
            if resume_training:
                last_checkpoint = trainer_utils.get_last_checkpoint(checkpoint_dir)
                if last_checkpoint:
                    resume_from = last_checkpoint
                    training_status["logs"].append(f"Resuming from checkpoint: {last_checkpoint}")
            
            # Always create the model from scratch
            base_model = HubertModel.from_pretrained(MODEL_NAME)
            model = ContrastiveHuBERT(base_model)
            
            # If resuming, load the model state
            if resume_from:
                try:
                    model_path = os.path.join(resume_from, "pytorch_model.bin")
                    if os.path.exists(model_path):
                        model.load_state_dict(torch.load(model_path))
                        training_status["logs"].append("Loaded model state from checkpoint")
                except Exception as e:
                    training_status["logs"].append(f"Error loading checkpoint: {str(e)}")
            
            # Move to GPU if available
            if torch.cuda.is_available():
                model = model.to("cuda")
                training_status["logs"].append("Model moved to GPU")
                training_status["logs"].append(f"Model device: {next(model.parameters()).device}")
            else:
                training_status["logs"].append("No GPU detected; running on CPU (will be slow)")
            
            model.hubert.gradient_checkpointing_enable()
            
            # Training arguments - optimized for speed
            training_args = TrainingArguments(
                output_dir=checkpoint_dir,
                num_train_epochs=epochs,
                per_device_train_batch_size=batch_size,
                per_device_eval_batch_size=batch_size,
                learning_rate=learning_rate,
                warmup_ratio=0.05,  # Lowered for faster ramp-up
                save_steps=100,
                save_total_limit=3,
                eval_steps=100,  # More frequent eval for early stopping
                logging_steps=50,
                load_best_model_at_end=True,  # For early stopping
                fp16=torch.cuda.is_available(),
                report_to="none",
                logging_dir=os.path.join(project_path, "logs"),
                gradient_accumulation_steps=2,  # Added: Effective batch_size * 2 without more VRAM
                dataloader_num_workers=4,  # Added: Parallel data loading
                remove_unused_columns=False,
                evaluation_strategy="steps",
                resume_from_checkpoint=resume_from,
                metric_for_best_model="eval_loss",  # For early stopping
                greater_is_better=False
            )
            
            training_status["progress"] = "Initializing trainer..."
            
            trainer = VRAMMonitorTrainer(
                model=model,
                args=training_args,
                train_dataset=dataset["train"],
                eval_dataset=dataset["test"],
                data_collator=collate_fn(feature_extractor),
                callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]  # Added: Stop if eval loss doesn't improve for 3 evals
            )
            
            training_status["status"] = "training"
            training_status["progress"] = "Training started..."
            
            # Start training
            train_result = trainer.train(resume_from_checkpoint=resume_from)
            
            if not stop_training:
                # Save final model
                training_status["progress"] = "Saving model..."
                
                # Save RVC-compatible model
                base_model = model.hubert
                base_model.save_pretrained(output_dir)
                feature_extractor.save_pretrained(output_dir)
                
                # Save full state dict for resuming
                torch.save(model.state_dict(), os.path.join(output_dir, "pytorch_model.bin"))
                
                # Update project config
                config_path = os.path.join(project_path, "config.json")
                with open(config_path, "r") as f:
                    config = json.load(f)
                
                config.update({
                    "last_trained": datetime.now().isoformat(),
                    "total_steps": trainer.state.global_step,
                    "status": "completed"
                })
                
                with open(config_path, "w") as f:
                    json.dump(config, f, indent=2)
                
                training_status["status"] = "completed"
                training_status["progress"] = f"✅ Training completed! Model saved to {output_dir}"
                training_status["logs"].append("Training completed successfully")
            
        except KeyboardInterrupt:
            training_status["status"] = "stopped"
            training_status["progress"] = "⏹️ Training stopped by user"
            training_status["logs"].append("Training interrupted by user")
        except Exception as e:
            training_status["status"] = "error"
            training_status["progress"] = f"❌ Training error: {str(e)}"
            training_status["logs"].append(f"Error: {str(e)}")
    
    training_thread = threading.Thread(target=train)
    training_thread.start()
    
    return "🚀 Training started! Check the status tab for progress.", gr.update(variant="secondary", interactive=False)

def stop_training_func():
    global stop_training, training_status
    stop_training = True
    training_status["status"] = "stopping"
    training_status["progress"] = "⏹️ Stopping training..."
    return "⏹️ Stopping training...", gr.update(variant="primary", interactive=True)

def get_training_status():
    return training_status["status"], training_status["progress"], "\n".join(training_status["logs"][-20:])

# ===== Gradio Interface =====
def update_project_info(project_name):
    if not project_name:
        return "Select a project to view details", "", "", "", ""
    
    info = ProjectManager.get_project_info(project_name)
    if not info:
        return "Project not found", "", "", "", ""
    
    details = f"""
**Project:** {info['name']}
**Created:** {info['created'][:19]}
**Last Trained:** {info.get('last_trained', 'Never')[:19] if info.get('last_trained') else 'Never'}
**Total Steps:** {info.get('total_steps', 0)}
**Status:** {info.get('status', 'Unknown')}

**Audio Files:** {info['audio_files']} raw, {info['processed_files']} processed
**Dataset Cache:** {'✅ Exists' if info['has_dataset_cache'] else '❌ Not created'}
**Checkpoints:** {len(info['checkpoints'])} available
    """
    
    return details, info.get('batch_size', 8), info.get('learning_rate', 3e-5), info.get('epochs', 30), info['name']

def refresh_all_projects():
    """Refresh all project dropdowns simultaneously"""
    return ProjectManager.get_all_dropdown_updates()

def update_training_tab():
    status, progress, logs = get_training_status()
    if training_status["status"] in ["idle", "completed", "error", "stopped"]:
        start_btn_update = gr.update(interactive=True)
        stop_btn_update = gr.update(interactive=False)
    elif training_status["status"] in ["training", "starting"]:
        start_btn_update = gr.update(interactive=False)
        stop_btn_update = gr.update(interactive=True)
    else:
        start_btn_update = gr.update()
        stop_btn_update = gr.update()
    
    return progress, logs, start_btn_update, stop_btn_update

# Create Gradio interface
with gr.Blocks(title="mHuBERT Training Manager", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎵 mHuBERT Training Manager")
    gr.Markdown("Project-based training interface for mHuBERT models, similar to RVC workflow")
    
    with gr.Tabs():
        # Project Management Tab
        with gr.TabItem("📁 Projects"):
            with gr.Row():
                with gr.Column(scale=2):
                    project_dropdown = gr.Dropdown(
                        label="Select Project",
                        choices=ProjectManager.get_projects(),
                        value=ProjectManager.get_projects()[0] if ProjectManager.get_projects() else None,
                        interactive=True
                    )
                   
                
                    with gr.Column(scale=2):
                        refresh_btn = gr.Button("🔄 Refresh Projects", size="sm") 
                        project_info = gr.Markdown("Select a project to view details")
                        gr.Markdown("### Create New Project")
                        new_project_name = gr.Textbox(label="Project Name", placeholder="my_voice_model")
                        audio_files = gr.File(
                            label="Upload Audio Files",
                            file_count="multiple",
                            type="filepath",
                            file_types=[".wav", ".mp3", ".flac", ".ogg"]
                        )
                        create_btn = gr.Button("➕ Create Project", variant="primary")
                        create_status = gr.Markdown("")
            
            # Project details update
            project_dropdown.change(
                fn=update_project_info,
                inputs=[project_dropdown],
                outputs=[project_info, gr.State(), gr.State(), gr.State(), gr.State()]
            )
        
        # Preprocessing Tab
        with gr.TabItem("🔄 Preprocessing"):
            with gr.Row():
                with gr.Column():
                    prep_project = gr.Dropdown(
                        label="Select Project",
                        choices=ProjectManager.get_projects(),
                        value=ProjectManager.get_projects()[0] if ProjectManager.get_projects() else None
                    )
                    
                    gr.Markdown("""
                    ### Instructions:
                    1. Place your audio files (WAV, MP3, FLAC, OGG) in the `raw_audio` folder of your project
                    2. Audio should be 1-30 seconds long
                    3. Click 'Start Preprocessing' to process all audio files (now chunks long files for speed)
                    """)
                    
                    preprocess_btn = gr.Button("🚀 Start Preprocessing", variant="primary")
                    preprocess_status = gr.Markdown("")
            
            preprocess_btn.click(
                fn=preprocess_audio,
                inputs=[prep_project],
                outputs=[preprocess_status, preprocess_btn],
                show_progress=True
            )
        
        # Training Tab
        with gr.TabItem("🚀 Training"):
            with gr.Row():
                with gr.Column(scale=2):
                    train_project = gr.Dropdown(
                        label="Select Project",
                        choices=ProjectManager.get_projects(),
                        value=ProjectManager.get_projects()[0] if ProjectManager.get_projects() else None
                    )
                    
                    with gr.Row():
                        batch_size = gr.Number(label="Batch Size", value=8, minimum=1, maximum=16)
                        learning_rate = gr.Number(label="Learning Rate", value=3e-5, minimum=1e-6, maximum=1e-3)
                        epochs = gr.Number(label="Epochs", value=30, minimum=1, maximum=1000)
                    
                    resume_training = gr.Checkbox(label="Resume from checkpoint", value=True)
                    
                    with gr.Row():
                        start_btn = gr.Button("🚀 Start Training", variant="primary", interactive=True)
                        stop_btn = gr.Button("⏹️ Stop Training", variant="stop", interactive=False)
                    
                    train_logs = gr.Textbox(
                        label="Training Logs",
                        lines=10,
                        max_lines=20,
                        interactive=False,
                        autoscroll=True
                    )
                    train_status = gr.Markdown("")
                
                with gr.Column(scale=1):
                    gr.Markdown("### VRAM Usage Guide")
                    gr.Markdown("""
                    **RTX 4070 Super (12GB):**
                    - Batch 10: ~11GB (Fast)
                    - Batch 8: ~10.5GB (Optimal)
                    - Batch 6: ~9.2GB (Conservative) 
                    
                    **Training Tips:**
                    - Use batch 8+ with grad accum=2 for effective batch 16+
                    - Early stopping enabled to reduce unnecessary epochs
                    - Audio chunked to 10s for faster forwards
                    """)
            
            train_project.change(
                fn=update_project_info,
                inputs=[train_project],
                outputs=[gr.State(), batch_size, learning_rate, epochs, gr.State()]
            )
            
            start_btn.click(
                fn=start_training_thread,
                inputs=[train_project, batch_size, learning_rate, epochs, resume_training],
                outputs=[train_status, start_btn]
            )
            
            stop_btn.click(
                fn=stop_training_func,
                outputs=[train_status, start_btn]
            )
            
            # Manual refresh for training logs
            def update_training_logs():
                return training_status["progress"], "\n".join(training_status["logs"][-20:])
            
            refresh_logs_btn = gr.Button("🔄 Refresh Logs")
            refresh_logs_btn.click(
                fn=update_training_logs,
                outputs=[train_status, train_logs]
            )
        
        # Status Tab
        with gr.TabItem("📊 Status"):
            with gr.Column():
                status_display = gr.Markdown("Training Status: Idle")
                progress_display = gr.Markdown("No training in progress")
                logs_display = gr.Textbox(
                    label="Training Logs",
                    lines=15,
                    max_lines=15,
                    interactive=False
                )

                refresh_btn_status = gr.Button("🔄 Refresh Status")

                refresh_btn_status.click(
                    fn=get_training_status,
                    outputs=[status_display, progress_display, logs_display]
                )
    
    training_timer = gr.Timer(1)  # Tick every 1 second
    training_timer.tick(
        fn=update_training_tab,
        outputs=[train_status, train_logs, start_btn, stop_btn]
    )

    # Now that all components are defined, set up the project refresh events
    refresh_btn.click(
        fn=refresh_all_projects,
        outputs=[project_dropdown, prep_project, train_project]
    )
    
    create_btn.click(
        fn=ProjectManager.create_project,
        inputs=[new_project_name, audio_files],
        outputs=[create_status]
    ).then(
        fn=refresh_all_projects,
        outputs=[project_dropdown, prep_project, train_project]
    )

if __name__ == "__main__":
    # Set up argument parser
    parser = argparse.ArgumentParser(description="mHuBERT Training Manager")
    parser.add_argument(
        "--share",
        nargs="?",  # Makes the value optional
        const=True,  # Sets share=True if --share is provided without a value
        default=False,  # Sets share=False if --share is not provided
        type=lambda x: x.lower() == "true" if x is not None else True,  # Convert string to boolean, or True if no value
        help="Whether to share the Gradio app publicly. Use --share for True, or --share True/False."
    )
    args = parser.parse_args()

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=args.share,
        show_error=True
    )