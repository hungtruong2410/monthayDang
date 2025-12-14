import torch
from data import SimpleVocab
from models import Encoder, Decoder, Seq2Seq
from nltk.translate.bleu_score import corpus_bleu

from config import PAD_IDX, EOS_IDX, MAX_LEN

import sentencepiece as spm

sp_en = spm.SentencePieceProcessor()
sp_fr = spm.SentencePieceProcessor()

sp_en.load("data/spm_en.model")
sp_fr.load("data/spm_fr.model")

def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device)
    src_vocab = SimpleVocab.from_itos(ckpt["src_vocab_itos"])
    tgt_vocab = SimpleVocab.from_itos(ckpt["tgt_vocab_itos"])

    encoder = Encoder(len(src_vocab), ckpt["emb_dim"], ckpt["hid_dim"],
                      ckpt["n_layers"], ckpt["dropout"])
    decoder = Decoder(len(tgt_vocab), ckpt["emb_dim"], ckpt["hid_dim"],
                      ckpt["n_layers"], ckpt["dropout"])
    model = Seq2Seq(encoder, decoder, device).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model, src_vocab, tgt_vocab

def decode(model, src_ids, tgt_vocab):
    toks = model.beam_search_decode_tokens(src_ids, tgt_vocab, beam_size=5, max_len=MAX_LEN)
    return toks

# Load test BPE
src_lines = open("data/m30k/test.bpe.en").read().splitlines()
tgt_lines = open("data/m30k/test.bpe.fr").read().splitlines()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model, src_vocab, tgt_vocab = load_checkpoint("best_model.pth", device)

refs = []
hyps = []

for s, t in zip(src_lines, tgt_lines):
    s_ids = [src_vocab[x] if x in src_vocab.stoi else 0 for x in s.split()]

    pred = decode(model, s_ids, tgt_vocab)
    hyps.append(pred)

    refs.append([t.split()])  # BLEU expects list of refs

bleu = corpus_bleu(refs, hyps)
print("Corpus BLEU:", bleu * 100)
