import sys, random, joblib, torch
import torch.nn.functional as F
from common import list_clips
from tokens import encode
from model import EmotionLSTM, device

SEQ, BATCH = 256, 32
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 40
paths, labels, songs = list_clips(sys.argv[1])
held_out = set(joblib.load("classifier.joblib")["test_songs"])
data = [(encode(p), int(l)) for p, l, s in zip(paths, labels, songs) if s not in held_out]
model = EmotionLSTM().to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(EPOCHS):
    random.shuffle(data)
    total, count = 0.0, 0
    for i in range(0, len(data), BATCH):
        xs, es = [], []
        for seq, emo in data[i:i + BATCH]:
            start = random.randint(0, max(0, len(seq) - SEQ - 1))
            chunk = seq[start:start + SEQ + 1]
            xs.append(chunk + [-100] * (SEQ + 1 - len(chunk)))
            es.append(emo)
        xs = torch.tensor(xs, device=device)
        logits, _ = model(xs[:, :-1].clamp(min=0), torch.tensor(es, device=device))
        loss = F.cross_entropy(logits.transpose(1, 2), xs[:, 1:])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total, count = total + loss.item(), count + 1
    print(f"epoch {epoch + 1}: loss {total / count:.3f}", flush=True)
    torch.save(model.state_dict(), "generator.pt")
