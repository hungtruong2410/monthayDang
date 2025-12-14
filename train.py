# train.py
import math
from typing import List

import torch
import torch.nn as nn
import torch.optim as optim
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

from config import (
    set_seed,
    PAD_IDX,
    EOS_IDX,
    EMB_SIZE,
    HIDDEN_SIZE,
    NUM_LAYERS,
    DROPOUT,
    BATCH_SIZE,
    NUM_EPOCHS,
    LEARNING_RATE,
    MAX_LEN,
    CLIP,
)
from data import load_dataloaders, SimpleVocab
from models import Encoder, Decoder, Seq2Seq


# ---- 1. Chạy 1 epoch (train / eval) ----
def epoch_run(
    model: Seq2Seq,
    dataloader,
    optimizer,
    criterion,
    teacher_forcing_ratio: float,
    train: bool = True,
    clip: float = 1.0,
):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0

    for src, src_lens, tgt_inp, tgt_out in dataloader:
        if train:
            optimizer.zero_grad()

        # outputs: (tgt_len, B, vocab_size)
        outputs = model(src, src_lens, tgt_inp, teacher_forcing_ratio)
        vocab_size = outputs.shape[-1]

        # Bỏ timestep 0 (tương ứng <sos>)
        outputs_flat = outputs[1:].reshape(-1, vocab_size)
        tgt_out_flat = tgt_out[1:].reshape(-1)

        loss = criterion(outputs_flat, tgt_out_flat)

        if train:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()

        total_loss += loss.item()

    return total_loss / max(1, len(dataloader))


# ---- 2. Tính BLEU trên dataloader (test) ----
def compute_bleu(
    model: Seq2Seq,
    dataloader,
    tgt_vocab: SimpleVocab,
    max_len: int = 50,
    beam_size: int = 5,
) -> float:
    smoothie = SmoothingFunction().method4
    model.eval()
    total_bleu = 0.0
    n_sent = 0
    itos = tgt_vocab.get_itos()

    with torch.no_grad():
        for src, src_lens, tgt_inp, tgt_out in dataloader:
            batch_size = src.shape[1]

            for i in range(batch_size):
                src_len_i = src_lens[i].item()
                src_ids = src[:src_len_i, i].tolist()

                # decode bằng beam search
                pred_tokens = model.beam_search_decode_tokens(
                    src_ids, tgt_vocab, beam_size=beam_size, max_len=max_len
                )

                # reference tokens từ tgt_out
                ref_tokens: List[str] = []
                for idx in tgt_out[1:, i].tolist():
                    if idx == PAD_IDX:
                        continue
                    if idx == EOS_IDX:
                        break
                    ref_tokens.append(itos[idx])

                if not pred_tokens or not ref_tokens:
                    bleu = 0.0
                else:
                    bleu = sentence_bleu(
                        [ref_tokens],
                        pred_tokens,
                        smoothing_function=smoothie,
                    )

                total_bleu += bleu
                n_sent += 1

    return total_bleu / max(1, n_sent)


# ---- 3. Main train loop ----
def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Thư mục data (train.en, train.fr, val.en, val.fr, test.en, test.fr)
    DATA_DIR = "data/m30k"

    # Teacher forcing & early stopping
    TEACHER_FORCING = 0.5
    EARLY_STOP_PATIENCE = 3

    # 3 dataloader + vocab
    train_dl, val_dl, test_dl, src_vocab, tgt_vocab = load_dataloaders(
        DATA_DIR, BATCH_SIZE, device, max_len=MAX_LEN
    )

    INPUT_DIM = len(src_vocab)
    OUTPUT_DIM = len(tgt_vocab)

    # Khởi tạo encoder/decoder từ config
    encoder = Encoder(
        input_dim=INPUT_DIM,
        emb_dim=EMB_SIZE,
        hid_dim=HIDDEN_SIZE,
        n_layers=NUM_LAYERS,
        dropout=DROPOUT,
    )
    decoder = Decoder(
        output_dim=OUTPUT_DIM,
        emb_dim=EMB_SIZE,
        hid_dim=HIDDEN_SIZE,
        n_layers=NUM_LAYERS,
        dropout=DROPOUT,
    )
    model = Seq2Seq(encoder, decoder, device).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val = math.inf
    bad_epochs = 0

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = epoch_run(
            model,
            train_dl,
            optimizer,
            criterion,
            teacher_forcing_ratio=TEACHER_FORCING,
            train=True,
            clip=CLIP,
        )
        val_loss = epoch_run(
            model,
            val_dl,
            optimizer,
            criterion,
            teacher_forcing_ratio=0.0,
            train=False,
            clip=CLIP,
        )

        print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss + 1e-4 < best_val:
            best_val = val_loss
            bad_epochs = 0

            ckpt = {
                "model_state_dict": model.state_dict(),
                "src_vocab_itos": src_vocab.get_itos(),
                "tgt_vocab_itos": tgt_vocab.get_itos(),
                "emb_dim": EMB_SIZE,
                "hid_dim": HIDDEN_SIZE,
                "n_layers": NUM_LAYERS,
                "dropout": DROPOUT,
            }
            torch.save(ckpt, "best_model.pth")
            print("  -> Saved new best model.")
        else:
            bad_epochs += 1
            if bad_epochs >= EARLY_STOP_PATIENCE:
                print("Early stopping triggered.")
                break

    # ----- Load best model để evaluate BLEU -----
    ckpt = torch.load("best_model.pth", map_location=device)
    src_vocab = SimpleVocab.from_itos(ckpt["src_vocab_itos"])
    tgt_vocab = SimpleVocab.from_itos(ckpt["tgt_vocab_itos"])

    encoder = Encoder(
        input_dim=len(src_vocab),
        emb_dim=ckpt["emb_dim"],
        hid_dim=ckpt["hid_dim"],
        n_layers=ckpt["n_layers"],
        dropout=ckpt["dropout"],
    )
    decoder = Decoder(
        output_dim=len(tgt_vocab),
        emb_dim=ckpt["emb_dim"],
        hid_dim=ckpt["hid_dim"],
        n_layers=ckpt["n_layers"],
        dropout=ckpt["dropout"],
    )
    model = Seq2Seq(encoder, decoder, device).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    bleu = compute_bleu(model, test_dl, tgt_vocab, max_len=MAX_LEN, beam_size=5)
    print(f"\nBLEU score (test, beam search): {bleu:.4f}")

    # ----- In 5 ví dụ dịch mẫu -----
    print("\n=== 5 ví dụ dịch mẫu (beam search) ===")
    itos_src = src_vocab.get_itos()
    itos_tgt = tgt_vocab.get_itos()

    model.eval()
    n_print = 5
    count = 0

    with torch.no_grad():
        for src, src_lens, tgt_inp, tgt_out in test_dl:
            batch_size = src.shape[1]

            for i in range(batch_size):
                if count >= n_print:
                    break

                src_len_i = src_lens[i].item()
                src_ids = src[:src_len_i, i].tolist()
                src_tokens = [
                    itos_src[j] for j in src_ids if j not in (PAD_IDX, EOS_IDX)
                ]

                pred_tokens = model.beam_search_decode_tokens(
                    src_ids, tgt_vocab, beam_size=5, max_len=MAX_LEN
                )

                ref_tokens: List[str] = []
                for idx in tgt_out[1:, i].tolist():
                    if idx == PAD_IDX:
                        continue
                    if idx == EOS_IDX:
                        break
                    ref_tokens.append(itos_tgt[idx])

                print(f"\n[Sample {count+1}]")
                print("EN :", " ".join(src_tokens))
                print("FR ref:", " ".join(ref_tokens))
                print("FR pred:", " ".join(pred_tokens))

                count += 1

            if count >= n_print:
                break


if __name__ == "__main__":
    main()
