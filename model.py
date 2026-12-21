import torch
import torch.nn as nn
from tokens import VOCAB

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

class EmotionLSTM(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, dim)
        self.emo = nn.Embedding(4, dim)
        self.rnn = nn.LSTM(dim, dim, 2, batch_first=True, dropout=0.3)
        self.out = nn.Linear(dim, VOCAB)

    def forward(self, x, emotion, state=None):
        h, state = self.rnn(self.tok(x) + self.emo(emotion)[:, None], state)
        return self.out(h), state