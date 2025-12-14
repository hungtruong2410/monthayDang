# data_bpe.py — Dataset loader for SentencePiece BPE
import os
from collections import Counter
from typing import List, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from config import SPECIALS, UNK_IDX, PAD_IDX, SOS_IDX, EOS_IDX


# ==============================
# Simple Vocab (used for BPE)
# ==============================
class SimpleVocab:
    def __init__(self, counter: Counter = None, max_size: int = None, min_freq: int = 1):
        if counter is None:
            counter = Counter()

        # SPECIAL TOKENS FIRST
        self.itos = list(SPECIALS)

        # Add BPE tokens
        for tok, freq in counter.most_common():
            if freq < min_freq:
                break
            if tok in SPECIALS:
                continue
            if max_size is not None and len(self.itos) >= max_size:
                break
            self.itos.append(tok)

        self.stoi = {tok: i for i, tok in enumerate(self.itos)}

    @classmethod
    def from_itos(cls, itos):
        vocab = cls(counter=Counter())
        vocab.itos = list(itos)
        vocab.stoi = {tok: i for i, tok in enumerate(itos)}
        return vocab

    def __len__(self):
        return len(self.itos)

    def __getitem__(self, token):
        return self.stoi.get(token, UNK_IDX)

    def get_itos(self):
        return self.itos


# ==============================
# BPE Tokenizer (simple split)
# ==============================
def bpe_tokenizer(text: str):
    return text.strip().split()


# ==============================
# Dataset (Parallel EN–FR)
# ==============================
class ParallelTextDataset(Dataset):
    def __init__(self, src_path, tgt_path, max_len=100):
        self.pairs = []

        with open(src_path, "r", encoding="utf-8") as fs, \
             open(tgt_path, "r", encoding="utf-8") as ft:
            for s, t in zip(fs, ft):
                s = s.strip()
                t = t.strip()

                if not s or not t:
                    continue

                src_tokens = bpe_tokenizer(s)
                tgt_tokens = bpe_tokenizer(t)

                if len(src_tokens) == 0 or len(tgt_tokens) == 0:
                    continue

                if len(src_tokens) > max_len or len(tgt_tokens) > max_len:
                    continue

                self.pairs.append((src_tokens, tgt_tokens))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


# ==============================
# Build vocab
# ==============================
def make_vocab_from_dataset(dataset, max_src_size=8000, max_tgt_size=8000):
    src_counter, tgt_counter = Counter(), Counter()

    for s, t in dataset:
        src_counter.update(s)
        tgt_counter.update(t)

    src_vocab = SimpleVocab(src_counter, max_src_size)
    tgt_vocab = SimpleVocab(tgt_counter, max_tgt_size)

    return src_vocab, tgt_vocab


# ==============================
# Collator (padding / sorting)
# ==============================
class BatchCollator:
    def __init__(self, src_vocab, tgt_vocab, device):
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.device = device

    def __call__(self, batch):
        src_tensors, tgt_inp_tensors, tgt_out_tensors = [], [], []
        src_lens = []

        for src_tokens, tgt_tokens in batch:

            # -------- encode source --------
            src_ids = [self.src_vocab[t] for t in src_tokens]
            src_ids.append(EOS_IDX)
            src_tensor = torch.tensor(src_ids, dtype=torch.long)

            # -------- encode target --------
            tgt_ids = [self.tgt_vocab[t] for t in tgt_tokens]

            tgt_inp = [SOS_IDX] + tgt_ids
            tgt_out = tgt_ids + [EOS_IDX]

            tgt_inp_tensor = torch.tensor(tgt_inp, dtype=torch.long)
            tgt_out_tensor = torch.tensor(tgt_out, dtype=torch.long)

            src_tensors.append(src_tensor)
            tgt_inp_tensors.append(tgt_inp_tensor)
            tgt_out_tensors.append(tgt_out_tensor)
            src_lens.append(len(src_ids))

        # sort batch by descending source length
        src_lens = torch.tensor(src_lens, dtype=torch.long)
        src_lens, sort_idx = src_lens.sort(descending=True)

        src_tensors = [src_tensors[i] for i in sort_idx]
        tgt_inp_tensors = [tgt_inp_tensors[i] for i in sort_idx]
        tgt_out_tensors = [tgt_out_tensors[i] for i in sort_idx]

        # padding
        src_pad = pad_sequence(src_tensors, padding_value=PAD_IDX)
        tgt_inp_pad = pad_sequence(tgt_inp_tensors, padding_value=PAD_IDX)
        tgt_out_pad = pad_sequence(tgt_out_tensors, padding_value=PAD_IDX)

        return (
            src_pad.to(self.device),
            src_lens.to(self.device),
            tgt_inp_pad.to(self.device),
            tgt_out_pad.to(self.device),
        )


# ==============================
# DataLoader Builder
# ==============================
def load_dataloaders(data_dir, batch_size, device, max_len=100, num_workers=0):

    train_src = os.path.join(data_dir, "train.bpe.en")
    train_tgt = os.path.join(data_dir, "train.bpe.fr")

    val_src = os.path.join(data_dir, "val.bpe.en")
    val_tgt = os.path.join(data_dir, "val.bpe.fr")

    test_src = os.path.join(data_dir, "test.bpe.en")
    test_tgt = os.path.join(data_dir, "test.bpe.fr")

    train_ds = ParallelTextDataset(train_src, train_tgt, max_len=max_len)
    val_ds = ParallelTextDataset(val_src, val_tgt, max_len=max_len)
    test_ds = ParallelTextDataset(test_src, test_tgt, max_len=max_len)

    src_vocab, tgt_vocab = make_vocab_from_dataset(train_ds, 8000, 8000)

    collate = BatchCollator(src_vocab, tgt_vocab, device)

    train_dl = DataLoader(train_ds, batch_size, shuffle=True, collate_fn=collate)
    val_dl = DataLoader(val_ds, batch_size, shuffle=False, collate_fn=collate)
    test_dl = DataLoader(test_ds, batch_size, shuffle=False, collate_fn=collate)

    return train_dl, val_dl, test_dl, src_vocab, tgt_vocab
