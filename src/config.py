import torch

DATA_PATH = "data/2023_Oct_dataset_v2.csv"
SEQ_LENGTH = 12  # forecast up to X months
HORIZON = 12  # Maximum horizon for sequences (months)
N_STAGES = 4    # delinquency stages
BATCH_SIZE = 64
LEARNING_RATE = 0.002
EPOCHS = 50
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

