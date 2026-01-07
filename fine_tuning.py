import torch
from torch.utils.data import Dataset
from pathlib import Path

IGNORE_INDEX = -100

# Tokenize an input example and create labels with masking
def tokenize_and_mask(example, tokenizer, max_length):
    token_ids = tokenizer.encode(example)
    token_ids = token_ids[:max_length]

    input_ids = torch.tensor(token_ids, dtype=torch.long)
    labels = input_ids.clone()

    # Find output boundary in TEXT space
    marker = "Output:"
    marker_pos = example.find(marker)

    if marker_pos == -1:
        labels[:] = IGNORE_INDEX
        return input_ids, labels

    # Convert text position → token position
    prefix_text = example[: marker_pos + len(marker)]
    prefix_tokens = tokenizer.encode(prefix_text)

    output_start = len(prefix_tokens)

    labels[:output_start] = IGNORE_INDEX
    return input_ids, labels


# Dataset class for instruction-based fine-tuning
class InstructionDataset(Dataset):
    def __init__(self, path, tokenizer, max_length=512):
        # self.examples = Path(path).read_text(encoding="utf-8").split("\n\n")
        raw = Path(path).read_text(encoding="utf-8")
        self.examples = [
            "Instruction:" + block.strip()
            for block in raw.split("Instruction:")
            if block.strip()
        ]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        input_ids, labels = tokenize_and_mask(
            self.examples[idx],
            self.tokenizer,
            self.max_length
        )

        return {
            "input_ids": input_ids,
            "labels": labels
        }

# Collator to pad sequences in a batch
class InstructionCollator:
    def __init__(self, pad_token_id, ignore_index=-100):
        self.pad_token_id = pad_token_id
        self.ignore_index = ignore_index

    def __call__(self, batch):
        max_len = max(len(x["input_ids"]) for x in batch)

        input_ids = []
        labels = []
        attention_mask = []

        for x in batch:
            ids = x["input_ids"]
            labs = x["labels"]

            pad_len = max_len - len(ids)

            input_ids.append(
                torch.cat([ids, torch.full((pad_len,), self.pad_token_id)])
            )
            labels.append(
                torch.cat([labs, torch.full((pad_len,), self.ignore_index)])
            )
            attention_mask.append(
                torch.cat([torch.ones(len(ids)), torch.zeros(pad_len)])
            )

        return {
            "input_ids": torch.stack(input_ids),
            "labels": torch.stack(labels),
            "attention_mask": torch.stack(attention_mask),
        }

