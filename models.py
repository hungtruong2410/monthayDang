# models.py
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from config import PAD_IDX, SOS_IDX, EOS_IDX
from data import SimpleVocab


class Encoder(nn.Module):
    def __init__(self, input_dim: int, emb_dim: int, hid_dim: int,
                 n_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim, padding_idx=PAD_IDX)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            emb_dim, hid_dim,
            num_layers=n_layers,
            dropout=dropout,
        )

    def forward(self, src: torch.Tensor, src_lens: torch.Tensor):
        """
        src: (src_len, B)
        src_lens: (B,)
        """
        embedded = self.dropout(self.embedding(src))  # (src_len, B, emb_dim)
        packed = pack_padded_sequence(embedded, src_lens.cpu(), enforce_sorted=True)
        outputs, (hidden, cell) = self.lstm(packed)
        # outputs: packed -> giải pack để dùng cho attention
        outputs, _ = pad_packed_sequence(outputs)  # (src_len, B, hid_dim)
        return outputs, hidden, cell


class Decoder(nn.Module):
    """
    Decoder với Luong-style attention (dot product).
    """
    def __init__(self, output_dim: int, emb_dim: int, hid_dim: int,
                 n_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.output_dim = output_dim
        self.embedding = nn.Embedding(output_dim, emb_dim, padding_idx=PAD_IDX)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            emb_dim, hid_dim,
            num_layers=n_layers,
            dropout=dropout,
        )
        # Kết hợp context (hid_dim) + decoder state (hid_dim)
        self.attn_combine = nn.Linear(hid_dim * 2, hid_dim)
        self.fc_out = nn.Linear(hid_dim, output_dim)

    def _calculate_attention(
        self,
        decoder_output: torch.Tensor,     # (B, hid_dim)
        encoder_outputs: torch.Tensor,    # (src_len, B, hid_dim)
        mask: torch.Tensor,               # (B, src_len) - 1 là token thật, 0 là pad
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Luong dot-product attention.
        """
        # encoder_outputs: (B, src_len, hid_dim)
        enc = encoder_outputs.transpose(0, 1)  # (B, src_len, hid_dim)
        # decoder_output: (B, hid_dim) -> (B, hid_dim, 1)
        dec = decoder_output.unsqueeze(2)      # (B, hid_dim, 1)

        # scores: (B, src_len)
        scores = torch.bmm(enc, dec).squeeze(2)
        scores = scores.masked_fill(mask == 0, -1e9)
        attn_weights = torch.softmax(scores, dim=1)  # (B, src_len)

        # context: (B, 1, src_len) x (B, src_len, hid_dim) -> (B, 1, hid_dim)
        context = torch.bmm(attn_weights.unsqueeze(1), enc).squeeze(1)  # (B, hid_dim)
        return context, attn_weights

    def forward(
        self,
        input: torch.Tensor,               # (B,)
        hidden: torch.Tensor,              # (n_layers, B, hid_dim)
        cell: torch.Tensor,                # (n_layers, B, hid_dim)
        encoder_outputs: torch.Tensor,     # (src_len, B, hid_dim)
        mask: torch.Tensor,                # (B, src_len)
    ):
        input = input.unsqueeze(0)  # (1, B)
        embedded = self.dropout(self.embedding(input))  # (1, B, emb_dim)

        output, (hidden, cell) = self.lstm(embedded, (hidden, cell))
        # output: (1, B, hid_dim)
        decoder_output = output.squeeze(0)  # (B, hid_dim)

        context, attn_weights = self._calculate_attention(
            decoder_output, encoder_outputs, mask
        )  # context: (B, hid_dim)

        combined = torch.tanh(
            self.attn_combine(torch.cat([decoder_output, context], dim=1))
        )  # (B, hid_dim)

        prediction = self.fc_out(combined)  # (B, output_dim)
        return prediction, hidden, cell, attn_weights


class Seq2Seq(nn.Module):
    def __init__(self, encoder: Encoder, decoder: Decoder, device: torch.device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    # -------- TRAIN FORWARD (teacher forcing + attention) --------
    def forward(
        self,
        src: torch.Tensor,
        src_lens: torch.Tensor,
        tgt_inp: torch.Tensor,
        teacher_forcing_ratio: float = 0.5,
    ):
        batch_size = src.shape[1]
        tgt_len = tgt_inp.shape[0]
        vocab_size = self.decoder.output_dim

        outputs = torch.zeros(tgt_len, batch_size, vocab_size, device=self.device)

        encoder_outputs, hidden, cell = self.encoder(src, src_lens)

        # mask: (B, src_len)
        mask = (src != PAD_IDX).transpose(0, 1)  # (B, src_len)

        input_token = tgt_inp[0, :]  # <sos>

        for t in range(1, tgt_len):
            logits, hidden, cell, _ = self.decoder(
                input_token, hidden, cell, encoder_outputs, mask
            )
            outputs[t] = logits
            top1 = logits.argmax(1)
            teacher_force = torch.rand(1).item() < teacher_forcing_ratio
            input_token = tgt_inp[t] if teacher_force else top1

        return outputs

    # -------- GREEDY DECODE (id level) --------
    def _greedy_decode_ids(
        self,
        src_ids: List[int],
        max_len: int = 50,
    ) -> List[int]:
        self.eval()
        src_tensor = torch.tensor(
            src_ids, dtype=torch.long, device=self.device
        ).unsqueeze(1)  # (src_len, 1)
        src_lens = torch.tensor([len(src_ids)], dtype=torch.long, device=self.device)

        out_ids: List[int] = []
        with torch.no_grad():
            encoder_outputs, hidden, cell = self.encoder(src_tensor, src_lens)
            mask = (src_tensor != PAD_IDX).transpose(0, 1)  # (1, src_len)
            input_token = torch.tensor([SOS_IDX], dtype=torch.long, device=self.device)

            for _ in range(max_len):
                logits, hidden, cell, _ = self.decoder(
                    input_token, hidden, cell, encoder_outputs, mask
                )
                top1 = logits.argmax(1)  # (1,)
                tok_id = top1.item()
                if tok_id in (EOS_IDX, PAD_IDX):
                    break
                out_ids.append(tok_id)
                input_token = top1
        return out_ids

    def greedy_decode_tokens(
        self,
        src_ids: List[int],
        tgt_vocab: SimpleVocab,
        max_len: int = 50,
    ) -> List[str]:
        out_ids = self._greedy_decode_ids(src_ids, max_len=max_len)
        itos = tgt_vocab.get_itos()
        return [itos[i] for i in out_ids]

    # -------- BEAM SEARCH (id level) --------
    def _beam_search_decode_ids(
        self,
        src_ids: List[int],
        beam_size: int = 5,
        max_len: int = 50,
    ) -> List[int]:
        self.eval()
        src_tensor = torch.tensor(
            src_ids, dtype=torch.long, device=self.device
        ).unsqueeze(1)  # (src_len, 1)
        src_lens = torch.tensor([len(src_ids)], dtype=torch.long, device=self.device)

        with torch.no_grad():
            encoder_outputs, hidden, cell = self.encoder(src_tensor, src_lens)
            mask = (src_tensor != PAD_IDX).transpose(0, 1)  # (1, src_len)

            # mỗi beam: (seq_ids, hidden, cell, log_prob)
            beams: List[Tuple[List[int], torch.Tensor, torch.Tensor, float]] = [
                ([SOS_IDX], hidden, cell, 0.0)
            ]
            completed: List[Tuple[List[int], float]] = []

            for _ in range(max_len):
                new_beams: List[Tuple[List[int], torch.Tensor, torch.Tensor, float]] = []
                for seq, h, c, log_p in beams:
                    last_token = seq[-1]
                    if last_token == EOS_IDX:
                        completed.append((seq, log_p))
                        continue

                    inp = torch.tensor([last_token], device=self.device)
                    logits, h_new, c_new, _ = self.decoder(
                        inp, h, c, encoder_outputs, mask
                    )
                    log_probs = torch.log_softmax(logits, dim=1)  # (1, V)
                    topk_logp, topk_idx = log_probs.topk(beam_size, dim=1)  # (1, K)

                    for k in range(beam_size):
                        tok_id = topk_idx[0, k].item()
                        new_seq = seq + [tok_id]
                        new_logp = log_p + topk_logp[0, k].item()
                        new_beams.append((new_seq, h_new, c_new, new_logp))

                if not new_beams:
                    break

                # chọn beam_size beam tốt nhất
                new_beams.sort(key=lambda x: x[3], reverse=True)
                beams = new_beams[:beam_size]

            if not completed:
                completed = [(seq, log_p) for (seq, _, _, log_p) in beams]

            completed.sort(key=lambda x: x[1], reverse=True)
            best_seq = completed[0][0]

            # bỏ SOS, cắt ở EOS
            out_ids: List[int] = []
            for tid in best_seq[1:]:
                if tid in (EOS_IDX, PAD_IDX):
                    break
                out_ids.append(tid)

            return out_ids

    def beam_search_decode_tokens(
        self,
        src_ids: List[int],
        tgt_vocab: SimpleVocab,
        beam_size: int = 5,
        max_len: int = 50,
    ) -> List[str]:
        out_ids = self._beam_search_decode_ids(
            src_ids, beam_size=beam_size, max_len=max_len
        )
        itos = tgt_vocab.get_itos()
        return [itos[i] for i in out_ids]
