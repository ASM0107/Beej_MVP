import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from datasets import Dataset
from peft import get_peft_model, LoraConfig, TaskType

# CONFIGURATION
MODEL_NAME = "gpt2"
DATA_PATH = "data.json"  # Path to your JSON file
OUTPUT_DIR = "./gpt2-lora-finetuned"

# LoRA CONFIG
lora_config = LoraConfig(
    r=8,  # Rank
    lora_alpha=32,
    target_modules=["c_attn"],  # GPT-2 attention
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM
)

def load_jsonl_data(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Expecting a list of {"prompt": ..., "completion": ...}
    texts = [d["prompt"] + d["completion"] for d in data]
    return {"text": texts}

def main():
    # Load data
    data_dict = load_jsonl_data(DATA_PATH)
    dataset = Dataset.from_dict(data_dict)

    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    # Apply LoRA
    model = get_peft_model(model, lora_config)

    # Tokenize
    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=256)

    tokenized_dataset = dataset.map(tokenize_function, batched=True)

    # Data collator
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=2,
        num_train_epochs=3,
        save_steps=100,
        save_total_limit=2,
        logging_steps=10,
        learning_rate=2e-4,
        fp16=torch.cuda.is_available(),
        report_to=[]
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )

    # Train
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    print(f"Model saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
