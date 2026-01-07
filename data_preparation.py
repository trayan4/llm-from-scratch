import torch
from torch.utils.data import Dataset, DataLoader
import tiktoken


# Dataset class for GPT-style language modeling
# Uses a sliding window approach to create overlapping sequences
class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        # Tokenize the entire text (including special tokens)
        # Include special tokens to denote the end of text
        # In this case, I use GPT-2 tokenizer
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})

        # Use a sliding window to chunk the book into overlapping sequences of max_length
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length] # Input sequence
            target_chunk = token_ids[i + 1: i + max_length + 1] # Target sequence (shifted by 1)
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    # Return the number of samples in the dataset
    def __len__(self):
        return len(self.input_ids)

    # Return a single sample (input-target pair) at the given index
    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]
    
# Function to create a DataLoader for the GPTDatasetV1
def create_dataloader_v1(txt,# Input text data
                         batch_size=4,# Batch size for DataLoader
                         max_length=256,# Maximum sequence length
                         stride=128,# Stride for sliding window
                         shuffle=True,# Whether to shuffle the data
                         drop_last=True,# Whether to drop the last incomplete batch
                         num_workers=0):# Number of worker processes for data loading
    # Initialize the GPT2 tokenizer
    tokenizer = tiktoken.get_encoding("gpt2")

    # Create dataset
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)

    # Create dataloader
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, num_workers=num_workers)

    return dataloader

# Utility functions for text-token conversions
def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
    encoded_tensor = torch.tensor(encoded).unsqueeze(0) # add batch dimension
    return encoded_tensor

# Utility function to convert token IDs back to text
def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0) # remove batch dimension
    return tokenizer.decode(flat.tolist())