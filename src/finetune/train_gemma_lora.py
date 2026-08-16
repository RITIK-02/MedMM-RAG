"""LoRA fine-tuning of the generator on RAG-shaped medical QA.

The previous version could not run: it loaded ``load_dataset("your_med_qa_dataset")``,
passed a plain dict where TRL expects an ``SFTConfig``, and set ``tokenizer=`` /
``max_seq_length=`` / ``packing=`` as trainer arguments, which current TRL takes
on the config object instead.

    python scripts/build_sft_dataset.py --n 20000
    python -m src.finetune.train_gemma_lora --epochs 1

Requires the optional extras: pip install peft trl accelerate
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.config import MODELS, PATHS


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODELS.generator)
    ap.add_argument("--train-file", default=str(PATHS.processed / "sft_pubmedqa.jsonl"))
    ap.add_argument("--val-file", default=str(PATHS.processed / "sft_pubmedqa_val.jsonl"))
    ap.add_argument("--output-dir", default=str(PATHS.root / "outputs" / "gemma_med_lora"))
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-seq-length", type=int, default=2048)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--merge", action="store_true", help="merge the adapter into the base weights when done")
    return ap.parse_args()


def main():
    args = parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoProcessor
    from trl import SFTConfig, SFTTrainer

    train_file = Path(args.train_file)
    if not train_file.exists():
        raise SystemExit(f"training file not found: {train_file}\nRun: python scripts/build_sft_dataset.py")

    data_files = {"train": str(train_file)}
    val_file = Path(args.val_file)
    if val_file.exists():
        data_files["validation"] = str(val_file)
    dataset = load_dataset("json", data_files=data_files)

    # gemma-3 instruct checkpoints are image-text models; load the processor so
    # the chat template matches what the serving side applies.
    processor = AutoProcessor.from_pretrained(args.model)
    tokenizer = getattr(processor, "tokenizer", processor)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        # Attention *and* MLP projections; q/v alone leaves most of the model untouched.
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    config = SFTConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=25,
        save_steps=500,
        save_total_limit=2,
        eval_strategy="steps" if "validation" in dataset else "no",
        eval_steps=500,
        bf16=torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,
        max_length=args.max_seq_length,
        packing=False,           # chat examples must not be packed across turns
        report_to=[],
    )

    trainer = SFTTrainer(
        model=args.model,
        args=config,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("validation"),
        peft_config=lora_config,
        processing_class=tokenizer,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    print(f"adapter saved to {args.output_dir}")

    if args.merge:
        merged_dir = f"{args.output_dir}_merged"
        model = trainer.model.merge_and_unload()
        model.save_pretrained(merged_dir)
        processor.save_pretrained(merged_dir)
        print(f"merged model saved to {merged_dir} - serve it with "
              f"MODEL_PATH={merged_dir} bash scripts/launch_vllm.sh")


if __name__ == "__main__":
    main()
