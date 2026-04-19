from pathlib import Path
import numpy as np
import evaluate
import torch

from datasets import load_dataset
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    TrainingArguments,
    Trainer,
    DefaultDataCollator,
)

# 👇 CHANGE ONLY THIS LINE FROM FACE VERSION
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "cropped" / "hand"

MODEL_NAME = "google/vit-base-patch16-224-in21k"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "models" / "hand_classifier"

# Load dataset
dataset = load_dataset("imagefolder", data_dir=str(DATA_DIR))

# Labels
labels = dataset["train"].features["label"].names
label2id = {label: i for i, label in enumerate(labels)}
id2label = {i: label for i, label in enumerate(labels)}

# Image processor
processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

def transform(example_batch):
    images = [img.convert("RGB") for img in example_batch["image"]]
    inputs = processor(images=images, return_tensors="pt")
    inputs["labels"] = example_batch["label"]
    return inputs

dataset = dataset.with_transform(transform)

# Model
model = AutoModelForImageClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(labels),
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True,
)

# Metric
metric = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return metric.compute(predictions=preds, references=labels)

# Training config
training_args = TrainingArguments(
    output_dir=str(OUTPUT_DIR),
    remove_unused_columns=False,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="epoch",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=5,
    learning_rate=5e-5,
    warmup_ratio=0.1,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    report_to="none",
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    processing_class=processor,
    data_collator=DefaultDataCollator(),
    compute_metrics=compute_metrics,
)

if __name__ == "__main__": 
    if torch.backends.mps.is_available():
        print("Using Apple Metal (MPS)")
    else:
        print("Using CPU")

    trainer.train()
    print(trainer.evaluate())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(OUTPUT_DIR))
    processor.save_pretrained(str(OUTPUT_DIR))