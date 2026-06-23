import torch
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import Trainer, TrainingArguments
from datasets import Dataset

# ------------------------
# データ例
# ------------------------

texts = [
    "I am very happy today",
    "I am extremely angry",
    "This makes me sad",
    "I am surprised",
    "I feel afraid"
]

labels = [2, 0, 3, 4, 1]

dataset = Dataset.from_dict({
    "text": texts,
    "label": labels
})

# ------------------------
# Tokenizer
# ------------------------

tokenizer = BertTokenizer.from_pretrained(
    "bert-base-uncased"
)

def tokenize(batch):
    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

dataset = dataset.map(tokenize)

# ------------------------
# Model
# ------------------------

model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=5
)

# ------------------------
# Training
# ------------------------

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    logging_steps=10
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset
)

trainer.train()

# ------------------------
# Prediction
# ------------------------

text = "I am feeling wonderful today"

inputs = tokenizer(
    text,
    return_tensors="pt",
    truncation=True,
    padding=True
)

with torch.no_grad():
    outputs = model(**inputs)

prediction = torch.argmax(
    outputs.logits,
    dim=1
)

emotion_map = {
    0:"anger",
    1:"fear",
    2:"joy",
    3:"sadness",
    4:"surprise"
}

print(
    emotion_map[prediction.item()]
)