Building a GPT-style Language Model from Scratch (PyTorch):
This project implements a decoder-only Transformer language model trained from scratch using PyTorch, inspired by Sebastian Raschka’s Build a Large Language Model from Scratch.
The model is pretrained on public-domain Project Gutenberg books and tokenized using the GPT-2 tokenizer (tiktoken). After pretraining, the model is instruction fine-tuned (Mini-InstructGPT style) on a curated dataset of instruction–response examples.

The goal of this project is educational and experimental:
• Understand how GPT-style LLMs work internally
• Implement training, evaluation, and generation from first principles
• Validate scaling behavior when moving from tiny datasets to larger corpora
• Explore supervised instruction fine-tuning on top of a pretrained base model

🔧 Features:
• Decoder-only Transformer architecture (GPT-style)
• GPT-2 BPE tokenizer via tiktoken
• Sliding-window causal language modeling for pretraining
• Train/validation split for both pretraining and fine-tuning
• Autoregressive text generation (greedy + top-k + temperature)
• Training on Project Gutenberg (public domain)
• Instruction fine-tuning with loss masking (Mini-InstructGPT approach)
• Support for multiple instruction task types:
    · Generation
    · Transformation
    · Extraction
    · Classification
    · Reasoned formatting

📂 Project Structure:
.
.
├── checkpoints/
├── fine_tuning_data_prep/
│   ├── 1_fine_tuning_data_cleaning.ipynb
│   ├── 2_fine_tuning_data_deduplication.ipynb
│   ├── 3_fine_tuning_data_normalization.ipynb
│   ├── fine_tuning.py
│   ├── .txt files
├── gutenberg_data_extraction/
│   ├── get_gutenberg_data.py
│   ├── preprocess_gutenberg_data.ipynb
│   └── gutenberg/
│       ├── raw/
│       └── cleaned/
├── attention_mechanism.py
├── data_preparation.py
├── model_training.py
├── text_generation.py
├── transformer_arch.py
└── llm_from_scratch.ipynb          # main pipeline


📚 Dataset:
Pretraining
• Source: Project Gutenberg (public domain)
• Books used:
    · Pride and Prejudice
    · Alice in Wonderland
    · Sherlock Holmes
    · Frankenstein
    · Moby Dick, etc.
• Total size:
    ~1.47M tokens (GPT-2 tokenizer)

Instruction Fine-Tuning:
• Data source: Synthetic instruction–response data generated with ChatGPT
• Instruction format:
    Instruction:
    <task description>

    Input:
    <optional input>

    Output:
    <expected response>

Task distribution (target):
• Generation
• Transformation
• Extraction
• Classification
• Reasoned formatting

Processing steps applied:
• Merging multiple task-specific .txt files
• Exact and near-duplicate removal
• Instruction stem capping
• Whitespace normalization
• Train/validation split

**Loss masking ensures only Output tokens contribute to training loss

🚀 Training:
Pretraining:
• Objective: Causal language modeling
• Optimizer: AdamW
• Context length: configurable via GPT_CONFIG_124M
• Device: CPU (MacBook Air M1)

Instruction Fine-Tuning:
• Objective: Supervised instruction following
• Base model: Pretrained GPT checkpoint
• Loss: CrossEntropyLoss with ignore_index = -100
• Only Output tokens are trained against (Instruction/Input masked)
• Fine-tuning code located in fine_tuning.py
• Supports checkpointing per epoch

🧪 Inference:
After fine-tuning, the model can:
• Continue literary passages
• Perform extraction tasks
• Follow transformation instructions
• Respond to classification prompts
• Generate structured, instruction-aligned outputs
Generation is performed using:
• Temperature sampling
• Top-k filtering
• Autoregressive decoding

⚠️ Notes:
• This project is not intended to reproduce GPT-2 performance
• Training is slow on CPU by design
• Instruction-following quality is limited by dataset size and compute
• Focus is on learning dynamics, and architecture understanding

🙏 Acknowledgements:
• Inspired by Build a Large Language Model from Scratch by Sebastian Raschka
• Uses GPT-2 tokenizer via OpenAI’s tiktoken
• Project Gutenberg for public-domain text
• Instruction data generated with ChatGPT for educational use