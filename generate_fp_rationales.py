import json
import torch
import random
import argparse
from transformers import AutoTokenizer
from inference import MultiTaskModel, preprocess_data_offline, generate_rationale_samples
from torch.utils.data import DataLoader
from inference import FastVulnerabilityDataset

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--test_data", type=str, required=True)
    parser.add_argument("--config", type=str, default="config.json")
    parser.add_argument("--batch_size", type=int, default=2)
    args = parser.parse_args()

    # Selected False Positive Indexes
    selected_indexes = [1039, 639, 168, 1932, 775, 219, 2213, 602, 1541, 1916, 20, 21, 23, 27, 31, 33, 35]

    # Load config
    with open(args.config, "r") as f:
        config_full = json.load(f)

    model_config = config_full["model"]
    gen_config = config_full["generation"]
    data_config = config_full["datasets"]["devign"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    # Load full test data
    with open(args.test_data, "r") as f:
        test_raw = json.load(f)
        if isinstance(test_raw, dict) and "val" in test_raw:
            test_raw = list(test_raw["val"].values())
        elif isinstance(test_raw, dict):
            test_raw = list(test_raw.values())

    # Filter only selected indexes
    selected_samples = []
    for idx in selected_indexes:
        if idx < len(test_raw):
            selected_samples.append(test_raw[idx])
        else:
            print(f"[WARNING] Index {idx} out of range")

    print(f"[INFO] Selected {len(selected_samples)} False Positive samples for rationale generation")

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_config["backbone"], trust_remote_code=True)

    model = MultiTaskModel(
        model_name=model_config["backbone"],
        num_cwe_classes=data_config["num_cwe_classes"],
        hidden_size=model_config["hidden_size"],
        dropout_rate=model_config["classifier_dropout"],
    )

    state = torch.load(args.model_path, map_location=device, weights_only=False)
    if list(state.keys())[0].startswith("module."):
        state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()

    # Preprocess
    test_proc = preprocess_data_offline(selected_samples, tokenizer, model_config, show_progress=True)
    test_loader = DataLoader(
        FastVulnerabilityDataset(test_proc, tokenizer.pad_token_id),
        batch_size=args.batch_size,
        shuffle=False,
    )

    # Generate Rationales
    generate_rationale_samples(
        model=model,
        loader=test_loader,
        raw_samples=selected_samples,
        tokenizer=tokenizer,
        device=device,
        config_model=model_config,
        gen_config=gen_config,
    )

if __name__ == "__main__":
    main()