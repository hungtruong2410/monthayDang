import sentencepiece as spm

sp_en = spm.SentencePieceProcessor()
sp_fr = spm.SentencePieceProcessor()

sp_en.load("data/spm_en.model")
sp_fr.load("data/spm_fr.model")

datasets = ["train", "val", "test"]

def encode(src_path, tgt_path, out_src, out_tgt):
    with open(src_path, "r", encoding="utf8") as fsrc, \
         open(tgt_path, "r", encoding="utf8") as ftgt, \
         open(out_src, "w", encoding="utf8") as fos, \
         open(out_tgt, "w", encoding="utf8") as fot:

        for s,t in zip(fsrc, ftgt):
            s = s.strip()
            t = t.strip()
            if not s or not t:
                continue

            s_ids = sp_en.encode(s, out_type=str)
            t_ids = sp_fr.encode(t, out_type=str)

            fos.write(" ".join(s_ids) + "\n")
            fot.write(" ".join(t_ids) + "\n")

for name in datasets:
    encode(
        f"data/m30k/{name}.en",
        f"data/m30k/{name}.fr",
        f"data/m30k/{name}.bpe.en",
        f"data/m30k/{name}.bpe.fr"
    )

print("Done BPE encoding!")
