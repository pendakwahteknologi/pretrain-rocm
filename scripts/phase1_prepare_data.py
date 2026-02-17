#!/usr/bin/env python3
"""Phase 1: Data preparation for character-level pre-training."""
import os
import re

def clean_gutenberg_text(input_file, output_file):
    """Remove Project Gutenberg headers and footers"""
    with open(input_file, 'r', encoding='utf-8') as f:
        text = f.read()

    # Find start marker
    start_pattern = r'\*\*\* START OF .+ \*\*\*'
    start_match = re.search(start_pattern, text)

    # Find end marker
    end_pattern = r'\*\*\* END OF .+ \*\*\*'
    end_match = re.search(end_pattern, text)

    if start_match and end_match:
        text = text[start_match.end():end_match.start()]
        print(f"[OK] Removed Project Gutenberg headers/footers")
    else:
        print("[WARNING] Could not find markers, using full text")

    # Basic cleaning
    text = text.strip()

    # Save cleaned text
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(text)

    # Stats
    chars = len(text)
    lines = text.count('\n')
    words = len(text.split())

    print(f"\n[INFO] Dataset Statistics:")
    print(f"  Characters: {chars:,}")
    print(f"  Lines: {lines:,}")
    print(f"  Words: {words:,}")
    print(f"  Approx tokens: {int(words * 1.3):,}")

    # Character vocabulary
    vocab = sorted(set(text))
    print(f"  Unique characters: {len(vocab)}")
    print(f"  Sample vocab: {repr(''.join(vocab[:20]))}")

    return text, vocab

def create_train_val_split(text, train_ratio=0.9):
    """Split into train/validation sets"""
    n = len(text)
    train_size = int(n * train_ratio)

    train_data = text[:train_size]
    val_data = text[train_size:]

    print(f"\n[INFO] Train/Val Split:")
    print(f"  Train: {len(train_data):,} chars ({train_ratio*100:.0f}%)")
    print(f"  Val: {len(val_data):,} chars ({(1-train_ratio)*100:.0f}%)")

    return train_data, val_data

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_file = os.path.join(base_dir, "data", "gutenberg_fauna.txt")
    output_file = os.path.join(base_dir, "data", "clean_text.txt")
    train_file = os.path.join(base_dir, "data", "train.txt")
    val_file = os.path.join(base_dir, "data", "val.txt")

    print("[INFO] Preparing data for character-level pre-training\n")

    # Clean
    text, vocab = clean_gutenberg_text(input_file, output_file)

    # Split
    train_data, val_data = create_train_val_split(text)

    # Save splits
    with open(train_file, 'w', encoding='utf-8') as f:
        f.write(train_data)
    with open(val_file, 'w', encoding='utf-8') as f:
        f.write(val_data)

    print(f"\n[SUCCESS] Data prepared!")
    print(f"  Clean text: {output_file}")
    print(f"  Train: {train_file}")
    print(f"  Val: {val_file}")
