# config.py
import random
import torch

# ======================
# SPECIAL TOKENS
# ======================

UNK, PAD, SOS, EOS = "<unk>", "<pad>", "<sos>", "<eos>"
SPECIALS = [UNK, PAD, SOS, EOS]

UNK_IDX, PAD_IDX, SOS_IDX, EOS_IDX = 0, 1, 2, 3

# ======================
# DATA PATHS (EN → FR)
# ======================

TRAIN_SRC = "data/m30k/train.en"
TRAIN_TGT = "data/m30k/train.fr"

VAL_SRC   = "data/m30k/val.en"
VAL_TGT   = "data/m30k/val.fr"

TEST_SRC  = "data/m30k/test.en"
TEST_TGT  = "data/m30k/test.fr"

# ======================
# MODEL CONFIG
# ======================

EMB_SIZE = 256
HIDDEN_SIZE = 256
NUM_LAYERS = 2
NUM_HEADS = 4            # nếu dùng Transformer
FFN_HIDDEN = 512         # feed-forward network size trong Transformer

DROPOUT = 0.1
MAX_LEN = 100            # max sequence length

# ======================
# TRAINING CONFIG
# ======================

BATCH_SIZE = 128
NUM_EPOCHS = 20
LEARNING_RATE = 1e-3
CLIP = 1.0               # gradient clipping

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ======================
# REPRODUCIBILITY
# ======================

def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
