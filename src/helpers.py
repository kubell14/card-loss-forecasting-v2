import torch

def pad_sequences(sequences, maxlen, dtype=torch.float):
    padded = torch.zeros(len(sequences), maxlen, sequences[0].shape[-1], dtype=dtype)
    lengths = []
    for i, seq in enumerate(sequences):
        length = min(len(seq), maxlen)
        padded[i, :length, :] = torch.tensor(seq[:length])
        lengths.append(length)
    return padded, lengths
