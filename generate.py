import sys, torch
from common import EMOTIONS
from tokens import BOS, decode
from model import EmotionLSTM, device

def load():
    m = EmotionLSTM().to(device)
    m.load_state_dict(torch.load("generator.pt", map_location=device))
    return m.eval()

@torch.no_grad()
def generate(model, emotion, out_path, length=1024, temperature=1.0, top_k=40):
    emo = torch.tensor([EMOTIONS.index(emotion)], device=device)
    x, state, seq = torch.tensor([[BOS]], device=device), None, []
    for _ in range(length):
        logits, state = model(x, emo, state)
        top, idx = torch.topk(logits[0, -1] / temperature, top_k)
        x = idx[torch.multinomial(top.softmax(0), 1)][None]
        seq.append(x.item())
    decode(seq, out_path)

if __name__ == "__main__":
    emotion = sys.argv[1] if len(sys.argv) > 1 else "happy"
    generate(load(), emotion, f"{emotion}.mid")
    print(f"wrote {emotion}.mid")
