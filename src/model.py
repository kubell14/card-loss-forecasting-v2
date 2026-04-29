"""
model.py — Transition-Aware LSTM for Credit Risk State Forecasting

Architecture:
  1. Encoder LSTM processes feature history → h_enc (feature-rich context vector)
  2. At each forecast step, the transition head receives:
     - h_enc DIRECTLY (not through a decoder cell that would wash it out)
     - Previous state embedding (conditions on current state)
     → Produces transition logits: P(next_state | prev_state, features)
  3. A learnable transition bias encodes structural constraints
     (absorbing states, impossible jumps) as soft priors

Why no decoder cell?
  The previous version used an LSTMCell decoder that took only the 16-dim
  state embedding as input. After a few steps, the decoder hidden state
  drifted to a fixed point determined by the state embeddings alone — 
  the feature-derived encoder output was forgotten. Result: identical
  predictions regardless of account features.

  This version concatenates h_enc directly into the transition head at
  every step, ensuring features always influence predictions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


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
        out = out.view(-1, self.horizon, self.output_size)
        return out


class TransitionAwareLSTM(nn.Module):
    
    def __init__(self, input_size, hidden_size, num_layers, horizon, output_size,
                 dropout=0.2, state_embed_dim=16):
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.horizon = horizon
        self.output_size = output_size
        self.state_embed_dim = state_embed_dim
        
        self.encoder_lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0
        )
        
        self.state_embedding = nn.Embedding(output_size, state_embed_dim)
        
        transition_input_dim = hidden_size + state_embed_dim
        self.transition_head = nn.Sequential(
            nn.Linear(transition_input_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, output_size)
        )
        
        self.transition_bias = nn.Parameter(torch.zeros(output_size, output_size))
        
        with torch.no_grad():
            # Mild self-stay preference only — let the network learn transition patterns
            for i in range(output_size):
                self.transition_bias[i, i] = 0.5
            # Absorbing state: charge-off is permanent (this is a domain truth, not a prior)
            self.transition_bias[3, :] = -3.0
            self.transition_bias[3, 3] = 5.0
    
    def encode(self, x, seq_lens):
        packed = nn.utils.rnn.pack_padded_sequence(
            x, seq_lens.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h_n, c_n) = self.encoder_lstm(packed)
        return h_n, c_n
    
    def forward(self, x, seq_lens, initial_states=None, teacher_targets=None, 
                target_mask=None, teacher_forcing_ratio=0.0):
        """
        Forward pass with scheduled sampling.
        
        teacher_forcing_ratio: float in [0, 1]
            Probability of using ground-truth prev_state at each step during training.
            1.0 = always use ground truth (pure teacher forcing — original behavior)
            0.0 = always use model's own predictions (autoregressive)
            Decay this from 1.0 → 0.0 over training to force feature learning.
            Ignored during eval (always uses own predictions).
        """
        batch_size = x.size(0)
        device = x.device
        
        h_n, c_n = self.encode(x, seq_lens)
        h_enc = h_n[-1]
        
        if initial_states is not None:
            prev_state = initial_states.clamp(0, self.output_size - 1)
        else:
            prev_state = torch.zeros(batch_size, dtype=torch.long, device=device)
        
        if teacher_targets is not None and target_mask is None:
            target_mask = (teacher_targets >= 0) & (teacher_targets < self.output_size)
        
        all_logits = []
        
        for t in range(self.horizon):
            state_emb = self.state_embedding(prev_state)
            transition_input = torch.cat([h_enc, state_emb], dim=1)
            raw_logits = self.transition_head(transition_input)
            bias = self.transition_bias[prev_state]
            logits = raw_logits + bias
            all_logits.append(logits)
            
            # Next prev_state: scheduled sampling during training
            model_pred = logits.argmax(dim=1)
            
            if teacher_targets is not None and self.training and teacher_forcing_ratio > 0:
                teacher_state = teacher_targets[:, t].clamp(0, self.output_size - 1)
                valid = target_mask[:, t] if target_mask is not None else torch.ones(batch_size, dtype=torch.bool, device=device)
                
                # Per-sample coin flip: use teacher or model prediction
                use_teacher = (torch.rand(batch_size, device=device) < teacher_forcing_ratio) & valid
                prev_state = torch.where(use_teacher, teacher_state, model_pred)
            else:
                # Eval mode or no teacher targets: always autoregressive
                prev_state = model_pred
        
        return torch.stack(all_logits, dim=1)
    
    def forecast_step(self, h_enc, prev_state):
        """
        Single forecast step for production inference.
        
        Note: signature changed from (h_dec, c_dec, prev_state) to (h_enc, prev_state).
        h_enc is constant across all steps — no mutable state to track.
        """
        prev_state = prev_state.clamp(0, self.output_size - 1)
        state_emb = self.state_embedding(prev_state)
        transition_input = torch.cat([h_enc, state_emb], dim=1)
        raw_logits = self.transition_head(transition_input)
        bias = self.transition_bias[prev_state]
        return raw_logits + bias


class TransitionFocalLoss(nn.Module):
    
    def __init__(self, n_states=4, gamma=2.0, transition_weights=None):
        super().__init__()
        self.n_states = n_states
        self.gamma = gamma
        
        if transition_weights is not None:
            self.register_buffer('transition_weights', 
                                 torch.tensor(transition_weights, dtype=torch.float32))
        else:
            tw = torch.ones(n_states, n_states)
            tw[0, 0] = 1.0
            tw[0, 1] = 8.0
            tw[0, 2] = 10.0
            tw[0, 3] = 15.0
            tw[1, 0] = 3.0
            tw[1, 1] = 1.5
            tw[1, 2] = 6.0
            tw[1, 3] = 10.0
            tw[2, 0] = 4.0
            tw[2, 1] = 3.0
            tw[2, 2] = 1.5
            tw[2, 3] = 8.0
            tw[3, 0] = 20.0
            tw[3, 1] = 20.0
            tw[3, 2] = 20.0
            tw[3, 3] = 1.0
            self.register_buffer('transition_weights', tw)
    
    def forward(self, logits, targets, mask, prev_states=None):
        batch_size, horizon, n_states = logits.size()
        
        if prev_states is None:
            prev_states = torch.zeros_like(targets)
            prev_states[:, 1:] = targets[:, :-1]
        
        logits_flat = logits.view(-1, n_states)
        targets_flat = targets.view(-1)
        mask_flat = mask.view(-1).bool()
        prev_flat = prev_states.view(-1)
        
        valid_logits = logits_flat[mask_flat]
        valid_targets = targets_flat[mask_flat]
        valid_prev = prev_flat[mask_flat]
        
        if len(valid_logits) == 0:
            return torch.tensor(0.0, requires_grad=True, device=logits.device)
        
        valid_targets = valid_targets.clamp(0, self.n_states - 1)
        valid_prev = valid_prev.clamp(0, self.n_states - 1)
        
        sample_weights = self.transition_weights[valid_prev, valid_targets]
        
        ce_loss = F.cross_entropy(valid_logits, valid_targets, reduction='none')
        
        probs = F.softmax(valid_logits, dim=1)
        pt = probs.gather(1, valid_targets.unsqueeze(1)).squeeze(1)
        focal_weight = (1 - pt) ** self.gamma
        
        loss = sample_weights * focal_weight * ce_loss
        
        return loss.mean()