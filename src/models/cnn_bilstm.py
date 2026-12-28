import torch.nn as nn


class MusicEmotionCRNN(nn.Module):

    def __init__(self):

        super().__init__()

        # CNN Block 1
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # CNN Block 2
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # CNN Block 3
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=64,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        # Regression head
        self.regressor = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2),
            nn.Tanh()
        )

    def forward(self, x):

        # Spatial feature extraction
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)

        # Average across frequency dimension
        x = x.mean(dim=2)

        # Convert into a sequence
        x = x.permute(0, 2, 1).contiguous()

        # Temporal feature extraction
        x, _ = self.lstm(x)

        # Temporal aggregation
        x = x.mean(dim=1)

        # Emotion prediction
        return self.regressor(x)