from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer
import torch

MODEL_NAME = "google/gemma-3-4b-it"  # example, adjust as needed

def format_example(example):
    # Input: {"question": ..., "context": ..., "answer": ...}
    prompt = (
        "You are a medical assistant.\n"
        f"Question: {example['question']}\n"
        f"Answer: {example['answer']}"
    )
    return {"text": prompt}

def main():
    dataset = load_dataset("your_med_qa_dataset")  # or local
    dataset = dataset.map(format_example)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("validation"),
        max_seq_length=1024,
        packing=True,
        args=dict(
            per_device_train_batch_size=2,
            gradient_accumulation_steps=8,
            num_train_epochs=3,
            learning_rate=2e-4,
            logging_steps=50,
            output_dir="outputs/gemma_med_lora",
            bf16=True,
            save_steps=1000,
        ),
    )

    trainer.train()
    trainer.save_model("outputs/gemma_med_lora")

if __name__ == "__main__":
    main()
