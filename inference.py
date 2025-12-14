# inference.py
import torch

from config import EOS_IDX
from data import SimpleVocab, get_tokenizers
from models import Encoder, Decoder, Seq2Seq


def load_model(path: str, device):
    ckpt = torch.load(path, map_location=device)
    src_vocab = SimpleVocab.from_itos(ckpt["src_vocab_itos"])
    tgt_vocab = SimpleVocab.from_itos(ckpt["tgt_vocab_itos"])

    encoder = Encoder(len(src_vocab), ckpt["emb_dim"], ckpt["hid_dim"],
                      ckpt["n_layers"], ckpt["dropout"])
    decoder = Decoder(len(tgt_vocab), ckpt["emb_dim"], ckpt["hid_dim"],
                      ckpt["n_layers"], ckpt["dropout"])
    model = Seq2Seq(encoder, decoder, device).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, src_vocab, tgt_vocab


def translate(sentence: str, model: Seq2Seq, src_vocab: SimpleVocab,
              tgt_vocab: SimpleVocab, max_len: int = 50, beam_size: int = 5) -> str:
    en_tok, _ = get_tokenizers()
    tokens = en_tok(sentence.strip())
    src_ids = [src_vocab[t] for t in tokens] + [EOS_IDX]
    pred_tokens = model.beam_search_decode_tokens(
        src_ids, tgt_vocab, beam_size=beam_size, max_len=max_len
    )
    return " ".join(pred_tokens)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, src_vocab, tgt_vocab = load_model("best_model.pth", device)

    print("Nhập câu tiếng Anh (enter trống để thoát):")
    while True:
        s = input("EN> ").strip()
        if not s:
            break
        fr = translate(s, model, src_vocab, tgt_vocab)
        print("FR>", fr)
