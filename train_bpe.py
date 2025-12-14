import sentencepiece as spm

# Train BPE cho tiếng Anh
spm.SentencePieceTrainer.train(
    input="data/m30k/train.en",
    model_prefix="data/spm_en",
    vocab_size=8000,
    character_coverage=1.0,
    model_type="bpe"
)

# Train BPE cho tiếng Pháp
spm.SentencePieceTrainer.train(
    input="data/m30k/train.fr",
    model_prefix="data/spm_fr",
    vocab_size=8000,
    character_coverage=1.0,
    model_type="bpe"
)

print("Done training BPE!")
