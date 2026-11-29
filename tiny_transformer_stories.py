import argparse
import math
import os
import random
import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ==========================================
# STEP 1: Load & Explore TinyStories Dataset
# ==========================================
def load_and_explore_stories(num_stories: int = 1500):
    print("Loading roneneldan/TinyStories from Hugging Face...")
    ds = load_dataset("roneneldan/TinyStories", split="train")

    subset = ds.select(range(min(num_stories, len(ds))))
    stories = [s["text"].strip() for s in subset if s.get("text") and s["text"].strip()]

    lengths = [len(s) for s in stories]
    word_counts = [len(s.split()) for s in stories]

    print(f"\nLoaded {len(stories)} stories.")
    print(f"Character length -> min: {min(lengths)}, avg: {np.mean(lengths):.1f}, max: {max(lengths)}")
    print(f"Word count       -> min: {min(word_counts)}, avg: {np.mean(word_counts):.1f}, max: {max(word_counts)}\n")

    print("--- Sample Stories ---")
    for i in range(min(3, len(stories))):
        preview = stories[i][:240].replace("\n", " ")
        print(f"Story {i + 1} ({len(stories[i])} chars): {preview}...\n")

    return stories


# ==========================================
# STEP 2: Character-Level Tokenization
# ==========================================
class CharTokenizer:
    def __init__(self, corpus: str):
        chars = sorted(list(set(corpus)))
        self.stoi = {ch: idx for idx, ch in enumerate(chars)}
        self.itos = {idx: ch for idx, ch in enumerate(chars)}
        self.vocab_size = len(chars)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text if ch in self.stoi]

    def decode(self, tokens: list[int]) -> str:
        return "".join(self.itos[i] for i in tokens)


# ==========================================
# STEP 3: Next-Token Prediction Dataset
# ==========================================
class NextTokenDataset(Dataset):
    def __init__(self, token_ids: list[int], block_size: int):
        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = block_size

    def __len__(self):
        return max(0, (len(self.data) - 1) // self.block_size)

    def __getitem__(self, idx):
        start = idx * self.block_size
        end = start + self.block_size
        x = self.data[start:end]
        y = self.data[start + 1 : end + 1]
        return x, y


# ==========================================
# STEP 4: Tiny Transformer Architecture
# ==========================================
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        mask = torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size)
        self.register_buffer("causal_mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        weights = self.attn_drop(weights)

        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, block_size, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Residual connections + Pre-LayerNorm
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class TinyTransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        block_size: int = 128,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.block_size = block_size
        self.config = {
            "vocab_size": vocab_size,
            "block_size": block_size,
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "dropout": dropout,
        }

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(block_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, block_size, dropout) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.size()
        assert T <= self.block_size, f"Sequence length {T} exceeds block_size {self.block_size}"

        positions = torch.arange(0, T, device=idx.device).unsqueeze(0)
        x = self.drop(self.token_embedding(idx) + self.pos_embedding(positions))

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 200,
        temperature: float = 0.8,
        top_k: int | None = 20,
    ) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits, _ = self(idx_cond)
            next_logits = logits[:, -1, :] / max(temperature, 1e-5)

            if top_k is not None and top_k > 0:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx


# ==========================================
# STEPS 5–8: Init, Train, Monitor & Evaluate
# ==========================================
@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    count = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        total_loss += loss.item()
        count += 1
    avg_loss = total_loss / max(count, 1)
    perplexity = math.exp(min(avg_loss, 20))
    return avg_loss, perplexity


def train_and_evaluate(args, device: torch.device):
    stories = load_and_explore_stories(num_stories=args.num_stories)
    corpus = "\n\n".join(stories)

    tokenizer = CharTokenizer(corpus)
    token_ids = tokenizer.encode(corpus)
    print(f"Vocabulary size: {tokenizer.vocab_size} | Total encoded chars: {len(token_ids)}")

    split_idx = int(0.9 * len(token_ids))
    train_ids = token_ids[:split_idx]
    val_ids = token_ids[split_idx:]

    train_dataset = NextTokenDataset(train_ids, args.block_size)
    val_dataset = NextTokenDataset(val_ids, args.block_size)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # Step 5: Initialize model, loss (inside forward), and optimizer
    model = TinyTransformerLM(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    train_losses, val_losses = [], []

    print(f"\nTraining on {device} for {args.epochs} epochs (layers={args.n_layers}, heads={args.n_heads}, d_model={args.d_model})...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item()

        train_loss = running_loss / max(len(train_loader), 1)
        val_loss, val_ppl = evaluate_loader(model, val_loader, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(f"Epoch {epoch:02d}/{args.epochs:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Perplexity: {val_ppl:.2f}")

    # Step 7: Plot training and validation loss curves
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, args.epochs + 1), train_losses, marker="o", label="Train Loss")
    plt.plot(range(1, args.epochs + 1), val_losses, marker="s", label="Validation Loss")
    plt.title("Tiny Transformer Training vs. Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("loss_curve.png", dpi=150)
    plt.close()
    print("\nSaved loss curve to 'loss_curve.png'.")

    # Step 9: Generate story from prompt
    story_text = generate_from_prompt(
        model=model,
        tokenizer=tokenizer,
        device=device,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )
    print(f"\n=== Generated Story (Prompt: '{args.prompt}') ===\n{story_text}\n")

    # Step 11: Save trained model parameters, vocab, and config
    checkpoint = {
        "config": model.config,
        "model_state_dict": model.state_dict(),
        "stoi": tokenizer.stoi,
        "itos": tokenizer.itos,
        "train_losses": train_losses,
        "val_losses": val_losses,
    }
    torch.save(checkpoint, args.save_path)
    print(f"Saved model checkpoint to '{args.save_path}'.")
    return model, tokenizer


def generate_from_prompt(
    model: TinyTransformerLM,
    tokenizer: CharTokenizer,
    device: torch.device,
    prompt: str,
    max_new_tokens: int = 250,
    temperature: float = 0.8,
) -> str:
    encoded = tokenizer.encode(prompt)
    if not encoded:
        encoded = [0]
    ctx = torch.tensor([encoded], dtype=torch.long, device=device)
    out_ids = model.generate(ctx, max_new_tokens=max_new_tokens, temperature=temperature, top_k=20)[0].tolist()
    return tokenizer.decode(out_ids)


def load_saved_model(checkpoint_path: str, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt["config"]
    model = TinyTransformerLM(
        vocab_size=cfg["vocab_size"],
        block_size=cfg["block_size"],
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"],
        dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tokenizer = CharTokenizer("")
    tokenizer.stoi = ckpt["stoi"]
    tokenizer.itos = {int(k): v for k, v in ckpt["itos"].items()}
    tokenizer.vocab_size = len(tokenizer.stoi)
    return model, tokenizer


# ==========================================
# OPTIONAL: Gradio Chat / Story Window
# ==========================================
def launch_gradio(checkpoint_path: str, device: torch.device):
    import gradio as gr

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint '{checkpoint_path}' not found. Run training first.")

    model, tokenizer = load_saved_model(checkpoint_path, device)

    def chat_fn(message, history):
        prompt = message if message.strip() else "Once upon a time"
        return generate_from_prompt(model, tokenizer, device, prompt=prompt, max_new_tokens=250, temperature=0.8)

    demo = gr.ChatInterface(
        fn=chat_fn,
        title="Tiny Transformer Story Generator (Lab 3)",
        description="Enter a story starter like 'Once upon a time' to generate text from your trained Tiny Transformer.",
        examples=["Once upon a time", "One sunny morning, a little bear", "Lily had a secret box"],
    )
    demo.launch()


def parse_args():
    parser = argparse.ArgumentParser(description="PUSL 3205 Lab 3 - Tiny Transformer on TinyStories")
    parser.add_argument("--num_stories", type=int, default=1500)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--prompt", type=str, default="Once upon a time")
    parser.add_argument("--max_new_tokens", type=int, default=250)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--save_path", type=str, default="tiny_transformer_checkpoint.pt")
    parser.add_argument("--gradio", action="store_true", help="Launch Gradio interface using saved checkpoint")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    set_seed(42)
    device = get_device()
    if args.gradio:
        launch_gradio(args.save_path, device)
    else:
        train_and_evaluate(args, device)
