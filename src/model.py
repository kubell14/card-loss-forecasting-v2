import torch
import torch.nn as nn

class RNNLSTMHybrid(nn.Module):
    def __init__(self, input_dim, hidden_size, n_layers, n_stages):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_size, n_layers, batch_first=True)
        self.rnn = nn.RNN(hidden_size, hidden_size, 1, batch_first=True)
        self.fc = nn.Linear(hidden_size, n_stages)
        self.softmax = nn.Softmax(dim=-1)
    def forward(self, x):
        h_lstm, _ = self.lstm(x)
        h_rnn, _ = self.rnn(h_lstm)
        out = self.fc(h_rnn)
        out = self.softmax(out)
        return out
