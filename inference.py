import os
import sys
import time
import json
import re
import argparse
import random
import logging
import warnings
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    LogitsProcessorList,
    LogitsProcessor,
)
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

# System configurations
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)


# ==================== XAI UTILITIES (CPU/GPU SAFE) ====================
class TTFTProcessor(LogitsProcessor):
    """
    Tracks Time-To-First-Token during generation.
    On CUDA: uses torch.cuda.Event for precise GPU timing.
    On CPU:  uses time.perf_counter() for wall-clock timing.
    """
    def __init__(self, device):
        self.first_call = True
        self.recorded = False
        self.device = device
        
        if device.type == "cuda":
            self.ttft_event = torch.cuda.Event(enable_timing=True)
            self._ttft_wall = None
        else:
            self.ttft_event = None
            self._ttft_wall = None

    def __call__(self, input_ids, scores):
        if self.first_call:
            if self.device.type == "cuda":
                self.ttft_event.record()
            else:
                import time as _time
                self._ttft_wall = _time.perf_counter()
            self.first_call = False
            self.recorded = True
        return scores


# Preprocessing utilities
def normalize_c_code_soft(code):
    if not isinstance(code, str):
        return ""
    code = code.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")
    code = re.sub(r"\n\s*\n", "\n", code)
    code = re.sub(r" +$", "", code, flags=re.MULTILINE)
    return code.strip()


def sanitize_pair(code, text):
    patterns = [
        (r"(?i)bad_", "func_"),
        (r"(?i)_bad", "_func"),
        (r"(?i)good_", "func_"),
        (r"(?i)_good", "_func"),
        (r"(?i)cwe\d+", "vuln_id"),
        (r"(?i)cwe-\d+", "vuln_id"),
        (r"(?i)bad", "func"),
        (r"(?i)good", "func"),
        (r"(?i)safe", "func"),
        (r"(?i)vuln", "proc"),
    ]
    for pat, repl in patterns:
        code = re.sub(pat, repl, code)
    return code, text


def preprocess_data_offline(data_list, tokenizer, config_model, show_progress=True):
    processed_samples = []
    neutral_text = "Analyze code security."
    max_len = config_model["max_code_len"]

    iterator = (
        tqdm(data_list, desc="[INFO] Tokenizing", unit="seq")
        if show_progress
        else data_list
    )

    for item in iterator:
        code = normalize_c_code_soft(str(item.get("text", "")))
        raw_detail = str(item.get("detail", ""))
        label_bin = int(item.get("label", 0))
        code, clean_text = sanitize_pair(code, raw_detail)
        target_text = clean_text if len(clean_text) > 5 else neutral_text

        code_tokens = tokenizer(
            code,
            max_length=max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        text_tokens = tokenizer(
            target_text,
            max_length=config_model["max_desc_len"],
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        processed_samples.append(
            {
                "input_ids": code_tokens["input_ids"].flatten(),
                "attention_mask": code_tokens["attention_mask"].flatten(),
                "labels_ids": text_tokens["input_ids"].flatten(),
                "label_bin": torch.tensor(label_bin, dtype=torch.long),
            }
        )
    return processed_samples


# Dataset definition
class FastVulnerabilityDataset(Dataset):
    def __init__(self, processed_data, pad_id):
        self.data = processed_data
        self.pad_id = pad_id

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        final_labels = item["labels_ids"].clone()
        final_labels[final_labels == self.pad_id] = -100
        return {
            "input_ids": item["input_ids"],
            "attention_mask": item["attention_mask"],
            "label_bin": item["label_bin"],
        }


# Model architecture
class MultiTaskModel(nn.Module):
    def __init__(self, model_name, num_cwe_classes, hidden_size, dropout_rate):
        super().__init__()
        self.t5 = AutoModelForSeq2SeqLM.from_pretrained(
            model_name, trust_remote_code=True
        )
        self.t5.config.use_cache = True

        self.classifier_head = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, 2),
        )
        self.cwe_head = nn.Linear(hidden_size, num_cwe_classes)

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            encoder_outputs = self.t5.encoder(
                input_ids=input_ids, attention_mask=attention_mask, return_dict=True
            )
            mask_expanded = attention_mask.unsqueeze(-1).float()
            sum_embeddings = torch.sum(
                encoder_outputs.last_hidden_state * mask_expanded, 1
            )
            sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
            pooled_output = sum_embeddings / sum_mask

            logits_binary = self.classifier_head(pooled_output)
            logits_cwe = self.cwe_head(pooled_output)

        return logits_binary, logits_cwe


# ==================== EVALUATION AND FUSION LOGIC (CPU/GPU SAFE + JSON EXPORT) ====================
def semantic_aware_decision_fusion(
    model, loader, device, lambda_fuse, threshold, num_samples, tok_latency_ms,
    raw_samples=None, output_json=None
):
    model.eval()
    y_true, y_bin_probs, y_sem_conf = [], [], []
    detailed_results = []
    sample_idx = 0

    # ---- GPU warmup (guarded for CPU) ----
    print("[INFO] Executing warmup...")
    dummy_ids = torch.zeros((1, 512), dtype=torch.long, device=device)
    dummy_mask = torch.ones((1, 512), dtype=torch.long, device=device)
    with torch.no_grad():
        _ = model(dummy_ids, dummy_mask)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # ---- Timing: cuda.Event on GPU, perf_counter on CPU ----
    if device.type == "cuda":
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
    else:
        import time as _time
        start_wall = _time.perf_counter()

    print("[INFO] Executing Semantic-Aware Decision Fusion (SADF) Pipeline...")

    with torch.no_grad():
        for batch in tqdm(loader, desc="[INFO] Inference", unit="batch"):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)

            logits_bin, logits_cwe = model(ids, mask)

            probs_bin = torch.softmax(logits_bin, dim=1)[:, 1]
            probs_cwe = torch.sigmoid(logits_cwe)
            max_conf, _ = torch.max(probs_cwe, dim=1)

            batch_true = batch["label_bin"].cpu().numpy()
            batch_bin = probs_bin.cpu().numpy()
            batch_sem = max_conf.cpu().numpy()
            batch_cwe_logits = logits_cwe.cpu().numpy()

            y_true.extend(batch_true)
            y_bin_probs.extend(batch_bin)
            y_sem_conf.extend(batch_sem)

            # ---- Save per-sample details (for JSON export) ----
            if output_json is not None and raw_samples is not None:
                for i in range(len(batch_true)):
                    fused = (lambda_fuse * batch_bin[i]) + ((1 - lambda_fuse) * batch_sem[i])
                    pred = 1 if fused > threshold else 0

                    code_snippet = ""
                    if sample_idx < len(raw_samples):
                        code_snippet = str(raw_samples[sample_idx].get("text", ""))[:300]

                    detailed_results.append({
                        "index": sample_idx,
                        "binary_prob": float(batch_bin[i]),
                        "semantic_conf": float(batch_sem[i]),
                        "fused_score": float(fused),
                        "prediction": int(pred),
                        "ground_truth": int(batch_true[i]),
                        "cwe_logits": batch_cwe_logits[i].tolist(),
                        "code_preview": code_snippet,
                    })
                    sample_idx += 1

    # ---- Compute elapsed time (GPU vs CPU) ----
    if device.type == "cuda":
        end_event.record()
        torch.cuda.synchronize()
        total_det_latency_ms = start_event.elapsed_time(end_event)
    else:
        elapsed_wall = (_time.perf_counter() - start_wall) * 1000
        total_det_latency_ms = elapsed_wall

    avg_det_latency_ms = total_det_latency_ms / max(num_samples, 1)
    end_to_end_latency_ms = tok_latency_ms + avg_det_latency_ms

    y_true = np.array(y_true)
    fused_scores = (lambda_fuse * np.array(y_bin_probs)) + (
        (1 - lambda_fuse) * np.array(y_sem_conf)
    )
    preds = (fused_scores > threshold).astype(int)

    f1 = f1_score(y_true, preds, zero_division=0)
    acc = accuracy_score(y_true, preds)
    prec = precision_score(y_true, preds, zero_division=0)
    rec = recall_score(y_true, preds, zero_division=0)

    print("\n" + "=" * 60)
    print(f"{'EVALUATION METRICS':^60}")
    print("=" * 60)
    print(f"F1-Score         : {f1:.4f}")
    print(f"Recall           : {rec:.4f}")
    print(f"Precision        : {prec:.4f}")
    print(f"Accuracy         : {acc:.4f}")
    print("-" * 60)
    print(f"Total Samples    : {num_samples}")
    print(f"Tokenization (CPU)   : {tok_latency_ms:.2f} ms/sample")
    print(f"Detection (Encoder)  : {avg_det_latency_ms:.2f} ms/sample")
    print(f"Total Inference (E2E): {end_to_end_latency_ms:.2f} ms/sample")
    print("=" * 60 + "\n")

    # ---- JSON export ----
    if output_json is not None:
        os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(detailed_results, f, indent=2, ensure_ascii=False)
        print(f"[SUCCESS] Detailed predictions saved to: {output_json}")
        print(f"[INFO] Total records saved: {len(detailed_results)}")


# ==================== RATIONALE GENERATION (CPU/GPU SAFE) ====================
def generate_rationale_samples(
    model, loader, raw_samples, tokenizer, device, config_model, gen_config
):
    """
    Generate vulnerability rationales using beam search.
    Works on both CPU and GPU with proper timing instrumentation.
    """
    model.eval()
    base_model = model.module if isinstance(model, nn.DataParallel) else model

    all_generated_texts = []
    all_preds = []
    all_labels = []
    num_samples = len(raw_samples)

    total_ttft_ms = 0.0
    total_gen_ms = 0.0
    num_batches = 0

    # ---- GPU warmup (guarded for CPU) ----
    print("[INFO] Executing warmup for generation...")
    dummy_ids = torch.zeros((1, 16), dtype=torch.long, device=device)
    dummy_mask = torch.ones((1, 16), dtype=torch.long, device=device)
    with torch.no_grad():
        _ = base_model.t5.generate(
            input_ids=dummy_ids,
            attention_mask=dummy_mask,
            max_new_tokens=2,
            num_beams=gen_config.get("num_beams", 4),
        )
    if device.type == "cuda":
        torch.cuda.synchronize()

    # ---- Timing setup (CPU vs GPU) ----
    if device.type == "cuda":
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
    else:
        start_event = None
        end_event = None

    print(f"[INFO] Generating rationales using Beam Search...")

    for batch in tqdm(loader, desc="[INFO] Generation", unit="batch"):
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["label_bin"].to(device)

        ttft_tracker = TTFTProcessor(device)
        processors = LogitsProcessorList([ttft_tracker])

        try:
            # Start timing
            if device.type == "cuda":
                start_event.record()
            else:
                import time as _time
                start_wall = _time.perf_counter()

            # Generate rationales
            gen_ids = base_model.t5.generate(
                input_ids=ids,
                attention_mask=mask,
                max_length=config_model["max_desc_len"],
                num_beams=gen_config["num_beams"],
                no_repeat_ngram_size=gen_config["no_repeat_ngram_size"],
                repetition_penalty=gen_config["repetition_penalty"],
                length_penalty=gen_config["length_penalty"],
                early_stopping=True,
                logits_processor=processors,
            )

            # End timing
            if device.type == "cuda":
                end_event.record()
                torch.cuda.synchronize()
            else:
                end_wall = _time.perf_counter()

            # Accumulate TTFT (Time To First Token)
            if ttft_tracker.recorded:
                if device.type == "cuda":
                    total_ttft_ms += start_event.elapsed_time(ttft_tracker.ttft_event)
                else:
                    total_ttft_ms += (ttft_tracker._ttft_wall - start_wall) * 1000

            # Accumulate total generation time
            if device.type == "cuda":
                total_gen_ms += start_event.elapsed_time(end_event)
            else:
                total_gen_ms += (end_wall - start_wall) * 1000

            num_batches += 1

            # Get binary predictions
            with torch.no_grad():
                logits_bin, _ = model(ids, mask)
                preds_bin = torch.argmax(logits_bin, dim=1)

            # Decode and store results
            all_generated_texts.extend(
                tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            )
            all_preds.extend(preds_bin.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"\n[FATAL] Out Of Memory during generation.")
                print(f"        Action Required: Decrease batch_size or num_beams")
                sys.exit(1)
            raise e

    # Compute averages
    avg_ttft_ms = total_ttft_ms / max(num_samples, 1)
    avg_gen_ms = total_gen_ms / max(num_samples, 1)

    # Print qualitative results
    print("\n" + "=" * 80)
    print(f"{'QUALITATIVE CASE STUDIES':^80}")
    print("=" * 80)

    for i in range(num_samples):
        ground_truth = "VULNERABLE" if all_labels[i] == 1 else "SAFE"
        prediction = "VULNERABLE" if all_preds[i] == 1 else "SAFE"
        status = "MATCH" if all_labels[i] == all_preds[i] else "MISMATCH"

        raw_code = raw_samples[i].get("text", "")
        display_code = raw_code[:400].strip() + (
            "\n[... TRUNCATED ...]" if len(raw_code) > 400 else ""
        )

        print(f"\nSAMPLE ID: {i + 1} | STATUS: {status}")
        print(f"Ground Truth : {ground_truth}")
        print(f"Prediction   : {prediction}")
        print("-" * 80)
        print("[Code Snippet]:")
        print(f"{display_code}")
        print("-" * 80)
        print("[Generated Rationale]:")
        print(f"{all_generated_texts[i]}")
        print("=" * 80)

    print(f"\n[METRICS] XAI Generation Latency Breakdown (Amortized):")
    print(f"          Time To First Token (TTFT) : {avg_ttft_ms:.2f} ms/sample")
    print(f"          Total Generation Time      : {avg_gen_ms:.2f} ms/sample\n")

# ==================== MAIN EXECUTION ====================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DOR-Vul Inference Pipeline")
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["reveal", "devign"],
        required=True,
        help="Target dataset config name",
    )
    parser.add_argument(
        "--model_path", type=str, required=True, help="Path to the trained .pt weights"
    )
    parser.add_argument(
        "--test_data", type=str, required=True, help="Path to the test JSON file"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.json",
        help="Path to pipeline configuration",
    )
    parser.add_argument(
        "--batch_size", type=int, default=16, help="Inference batch size"
    )
    parser.add_argument(
        "--show_rationales",
        type=int,
        default=0,
        help="If > 0, skips evaluation and generates N rationales",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default=None,
        help="Path to save detailed per-sample predictions JSON (e.g. results/detailed_predictions_devign.json)",
    )
    args = parser.parse_args()

    # ---- Load config ----
    try:
        with open(args.config, "r") as f:
            config_full = json.load(f)
    except FileNotFoundError:
        print(f"[ERROR] Configuration file '{args.config}' not found.")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"[ERROR] Invalid JSON syntax in '{args.config}': {str(e)}")
        sys.exit(1)

    try:
        sys_config = config_full["system"]
        model_config = config_full["model"]
        gen_config = config_full["generation"]
        data_config = config_full["datasets"][args.dataset]
    except KeyError as e:
        print(f"[ERROR] Missing required configuration key: {str(e)}")
        sys.exit(1)

    # ---- Device (CPU/GPU auto-detect) ----
    device = torch.device(
        sys_config["device_preference"] if torch.cuda.is_available() else "cpu"
    )
    print(f"[INFO] Initialized System Device: {device}")

    if not args.test_data.endswith(".json"):
        print("[ERROR] Strict Policy: Only JSON format is supported.")
        sys.exit(1)

    # ---- Load dataset ----
    print(f"[INFO] Loading {args.dataset.upper()} Dataset...")
    try:
        with open(args.test_data, "r") as f:
            test_raw = json.load(f)
            if isinstance(test_raw, dict) and "val" in test_raw:
                test_raw = list(test_raw["val"].values())
            elif isinstance(test_raw, dict):
                test_raw = list(test_raw.values())
    except FileNotFoundError:
        print(f"[ERROR] Dataset file '{args.test_data}' not found.")
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] Failed to parse dataset '{args.test_data}': {str(e)}")
        sys.exit(1)

    # ---- Load tokenizer ----
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_config["backbone"], trust_remote_code=True
        )
    except Exception as e:
        print(
            f"[ERROR] Failed to load tokenizer '{model_config['backbone']}': {str(e)}"
        )
        sys.exit(1)

    # ---- Construct model ----
    print("[INFO] Constructing Computational Graph...")
    try:
        model = MultiTaskModel(
            model_name=model_config["backbone"],
            num_cwe_classes=data_config["num_cwe_classes"],
            hidden_size=model_config["hidden_size"],
            dropout_rate=model_config["classifier_dropout"],
        )
    except Exception as e:
        print(f"[ERROR] Failed to construct model: {str(e)}")
        sys.exit(1)

    # ---- Load weights ----
    print("[INFO] Loading Model Weights...")
    try:
        state = torch.load(args.model_path, map_location=device, weights_only=False)
        if list(state.keys())[0].startswith("module."):
            state = {k.replace("module.", ""): v for k, v in state.items()}
        model.load_state_dict(state, strict=False)
        model.to(device)
    except FileNotFoundError:
        print(f"[ERROR] Weights file '{args.model_path}' not found.")
        sys.exit(1)
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(
                "[FATAL] CUDA Out Of Memory during model loading. Check GPU utilization."
            )
            sys.exit(1)
        print(
            f"[ERROR] Failed to map weights to model. Architecture mismatch? {str(e)}"
        )
        sys.exit(1)

    # ---- XAI Mode (rationale generation) ----
    if args.show_rationales > 0:
        print(
            f"[INFO] XAI Mode Activated: Selecting {args.show_rationales} balanced samples. Bypassing global evaluation."
        )
        vuln_samples = [x for x in test_raw if int(x.get("label", 0)) == 1]
        safe_samples = [x for x in test_raw if int(x.get("label", 0)) == 0]

        vuln_count = min(
            args.show_rationales // 2 + (args.show_rationales % 2), len(vuln_samples)
        )
        safe_count = args.show_rationales - vuln_count

        random_samples = random.sample(vuln_samples, vuln_count) + random.sample(
            safe_samples, safe_count
        )
        random.shuffle(random_samples)

        test_proc = preprocess_data_offline(
            random_samples, tokenizer, model_config, show_progress=False
        )
        gen_batch_size = min(8, args.batch_size)
        test_loader = DataLoader(
            FastVulnerabilityDataset(test_proc, tokenizer.pad_token_id),
            batch_size=gen_batch_size,
            shuffle=False,
        )

        generate_rationale_samples(
            model=model,
            loader=test_loader,
            raw_samples=random_samples,
            tokenizer=tokenizer,
            device=device,
            config_model=model_config,
            gen_config=gen_config,
        )

    # ---- Evaluation Mode ----
    else:
        print("[INFO] Pre-processing Evaluation Data...")
        t0 = time.perf_counter()
        test_proc = preprocess_data_offline(
            test_raw, tokenizer, model_config, show_progress=True
        )
        t1 = time.perf_counter()
        tok_latency_ms = ((t1 - t0) * 1000) / len(test_raw)

        test_loader = DataLoader(
            FastVulnerabilityDataset(test_proc, tokenizer.pad_token_id),
            batch_size=args.batch_size,
            shuffle=False,
        )

        semantic_aware_decision_fusion(
            model=model,
            loader=test_loader,
            device=device,
            lambda_fuse=data_config["lambda_fuse"],
            threshold=data_config["optimal_threshold"],
            num_samples=len(test_raw),
            tok_latency_ms=tok_latency_ms,
            raw_samples=test_raw,
            output_json=args.output_json,
        )