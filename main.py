import argparse
import math
from typing import List

import torch
import torch.nn as nn
import torch.optim as optim
import sentencepiece as spm


from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

from config import set_seed, PAD_IDX, SOS_IDX, EOS_IDX
from data_bpe import load_dataloaders, SimpleVocab
from models import Encoder, Decoder, Seq2Seq


# ======================================================
# TRAIN 1 EPOCH
# ======================================================
def train_epoch(model, dataloader, optimizer, criterion, teacher_forcing):
    model.train()
    total_loss = 0.0

    for src, src_lens, tgt_inp, tgt_out in dataloader:
        optimizer.zero_grad()

        outputs = model(src, src_lens, tgt_inp, teacher_forcing)
        vocab_size = outputs.shape[-1]

        loss = criterion(
            outputs[1:].reshape(-1, vocab_size),
            tgt_out[1:].reshape(-1)
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


# ======================================================
# COMPUTE BLEU (CORPUS)
# ======================================================
def evaluate_bleu(model, dataloader, tgt_vocab):
    smoothie = SmoothingFunction().method4
    refs, hyps = [], []

    itos = tgt_vocab.get_itos()
    model.eval()

    with torch.no_grad():
        for src, src_lens, tgt_inp, tgt_out in dataloader:
            B = src.shape[1]

            for i in range(B):
                L = src_lens[i].item()
                src_ids = src[:L, i].tolist()

                pred_tokens = model.beam_search_decode_tokens(
                    src_ids, tgt_vocab, beam_size=5
                )

                ref_tokens: List[str] = []
                for idx in tgt_out[1:, i].tolist():
                    if idx == PAD_IDX:
                        continue
                    if idx == EOS_IDX:
                        break
                    ref_tokens.append(itos[idx])

                if len(pred_tokens) == 0:
                    pred_tokens = ["<empty>"]

                hyps.append(pred_tokens)
                refs.append([ref_tokens])

    bleu = corpus_bleu(refs, hyps, smoothing_function=smoothie)
    return bleu * 100


# ======================================================
# MAIN
# ======================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--eval", action="store_true")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # ------------------ DATA ------------------
    DATA_DIR = "data/m30k"
    BATCH_SIZE = 64
    MAX_LEN = 100

    train_dl, val_dl, test_dl, src_vocab, tgt_vocab = load_dataloaders(
        DATA_DIR, BATCH_SIZE, device, max_len=MAX_LEN
    )

    # ------------------ MODEL PARAMS ------------------
    INPUT_DIM = len(src_vocab)
    OUTPUT_DIM = len(tgt_vocab)
    EMB_DIM = 512
    HID_DIM = 1024
    N_LAYERS = 2
    DROPOUT = 0.2

    encoder = Encoder(INPUT_DIM, EMB_DIM, HID_DIM, N_LAYERS, DROPOUT)
    decoder = Decoder(OUTPUT_DIM, EMB_DIM, HID_DIM, N_LAYERS, DROPOUT)
    model = Seq2Seq(encoder, decoder, device).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # ==================================================
    # TRAIN MODE
    # ==================================================
    if args.train:
        print("[*] Start training...")
        best_val = math.inf

        for epoch in range(1, 35):
            train_loss = train_epoch(
                model, train_dl, optimizer, criterion, teacher_forcing=0.5
            )
            val_loss = train_epoch(
                model, val_dl, optimizer, criterion, teacher_forcing=0.0
            )

            print(f"Epoch {epoch:02d} | train={train_loss:.4f} | val={val_loss:.4f}")

            if val_loss < best_val:
                best_val = val_loss
                torch.save(
                    {
                        "model": model.state_dict(),
                        "src_vocab": src_vocab.get_itos(),
                        "tgt_vocab": tgt_vocab.get_itos(),
                        "emb": EMB_DIM,
                        "hid": HID_DIM,
                        "layers": N_LAYERS,
                        "drop": DROPOUT,
                    },
                    "best_bpe_model.pt",
                )
                print("   -> saved best model!")

        print("[*] Training complete.")
        return

    # ==================================================
    # EVAL MODE
    # ==================================================
    if args.eval:
        print("[*] Loading checkpoint...")

        ckpt = torch.load("best_bpe_model.pt", map_location=device)

        src_vocab = SimpleVocab.from_itos(ckpt["src_vocab"])
        tgt_vocab = SimpleVocab.from_itos(ckpt["tgt_vocab"])

        encoder = Encoder(
            len(src_vocab),
            ckpt["emb"],
            ckpt["hid"],
            ckpt["layers"],
            ckpt["drop"],
        )
        decoder = Decoder(
            len(tgt_vocab),
            ckpt["emb"],
            ckpt["hid"],
            ckpt["layers"],
            ckpt["drop"],
        )

        model = Seq2Seq(encoder, decoder, device).to(device)
        model.load_state_dict(ckpt["model"])
        sp_en = spm.SentencePieceProcessor()
        sp_fr = spm.SentencePieceProcessor()
        sp_en.load("data/spm_en.model")
        sp_fr.load("data/spm_fr.model")


        print("[*] Evaluating BLEU...")
        bleu = evaluate_bleu(model, test_dl, tgt_vocab)
        print(f"[✓] BLEU Score: {bleu:.2f}\n")

        # -------- SAMPLE TRANSLATIONS --------
        print("===== SAMPLE TRANSLATIONS =====\n")

        itos_src = src_vocab.get_itos()
        itos_tgt = tgt_vocab.get_itos()

        model.eval()
        count = 0
        MAX_SHOW = 5

        with torch.no_grad():
            for src, src_lens, tgt_inp, tgt_out in test_dl:
                B = src.shape[1]

                for i in range(B):
                    if count >= MAX_SHOW:
                        break

                    L = src_lens[i].item()
                    src_ids = src[:L, i].tolist()

                    src_tokens = [
                        itos_src[j] for j in src_ids if j not in (PAD_IDX, EOS_IDX)
                    ]

                    pred_tokens = model.beam_search_decode_tokens(
                        src_ids, tgt_vocab, beam_size=8
                    )

                    ref_tokens: List[str] = []
                    for idx in tgt_out[1:, i].tolist():
                        if idx == PAD_IDX:
                            continue
                        if idx == EOS_IDX:
                            break
                        ref_tokens.append(itos_tgt[idx])

                    en_text = sp_en.decode(src_tokens)
                    fr_ref_text = sp_fr.decode(ref_tokens)
                    fr_pred_text = sp_fr.decode(pred_tokens)
                    print(f"[Sample {count+1}]")
                    print("EN :", en_text)
                    print("FR ref:", fr_ref_text)
                    print("FR pred:", fr_pred_text)


                    count += 1

                if count >= MAX_SHOW:
                    break

        return


if __name__ == "__main__":
    main()
