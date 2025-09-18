import torch.nn as nn

class RNNLSTMHybrid(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, horizon, output_size, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, horizon * output_size)
        )
        self.horizon = horizon
        self.output_size = output_size
        
    def forward(self, x, seq_lens):
        packed = nn.utils.rnn.pack_padded_sequence(x, seq_lens.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        last_hidden = h_n[-1]
        out = self.fc(last_hidden)
        out = out.view(-1, self.horizon, self.output_size)  # [batch, horizon, n_classes]
        return out

