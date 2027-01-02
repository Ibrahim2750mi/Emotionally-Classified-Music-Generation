"""Week 3: the generator. A small Transformer that reads the notes so far, plus valence and arousal, and predicts the next token."""
import torch
import torch.nn.functional as F
from torch import nn

from tokens import DURATIONS, FIRST, SIZES, START, STEP, VOCABULARY, transpose

CONTEXT = 1020          # tokens the model can look back on: 255 notes
UNKNOWN = float("nan")  # valence or arousal that nobody told us


class Block(nn.Module):
    """Attention (look back at earlier tokens), then a small network applied to each token."""

    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width), nn.Dropout(dropout))

    def forward(self, x, cache=None):
        b, t, w = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        if cache is not None:                       # when writing music: reuse the work done for earlier tokens
            if not cache:                           # reserve the full length once; growing it step by step fills the GPU
                cache[:] = [k.new_empty(b, self.heads, CONTEXT, w // self.heads) for _ in "kv"] + [0]
            begin, end = cache[2], cache[2] + t
            cache[0][:, :, begin:end], cache[1][:, :, begin:end], cache[2] = k, v, end
            k, v = cache[0][:, :, :end], cache[1][:, :, :end]
        # is_causal: a token can never look at what comes after it.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=t > 1, dropout_p=self.dropout if self.training else 0.0)
        x = x + F.dropout(self.out(y.transpose(1, 2).reshape(b, t, w)), self.dropout, self.training)
        return x + self.mlp(self.norm2(x))


class Generator(nn.Module):
    def __init__(self, width=384, layers=8, heads=6, dropout=0.1):
        super().__init__()
        self.config = dict(width=width, layers=layers, heads=heads, dropout=dropout)
        self.token = nn.Embedding(VOCABULARY, width)
        self.place = nn.Embedding(CONTEXT, width)
        # Valence, arousal and major/minor go in as three numbers, with three more that say whether each one is known.
        self.mood = nn.Sequential(nn.Linear(6, width), nn.GELU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(Block(width, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, VOCABULARY, bias=False)
        self.apply(self._start_small)
        self.head.weight = self.token.weight        # the same table reads tokens and writes them

    @staticmethod
    def _start_small(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, tokens, values, caches=None, offset=0):
        """tokens: (clips, length). values: (clips, 3), valence and arousal from 1 to 9 and
        9 for major or 1 for minor, each of them possibly UNKNOWN. All music is in C, so the same key always has the same role."""
        known = ~torch.isnan(values)
        scaled = torch.where(known, (values - 5) / 4, 0.0)
        mood = self.mood(torch.cat([scaled, known.float()], dim=1))
        places = torch.arange(offset, offset + tokens.shape[1], device=tokens.device)
        x = self.token(tokens) + self.place(places) + mood[:, None]
        for i, block in enumerate(self.blocks):
            x = block(x, None if caches is None else caches[i])
        return self.head(self.norm(x))


@torch.no_grad()
def write(model, values, seconds=10.0, strength=1.0, temperature=1.0, top_p=0.95, seed=None):
    """Write one clip per row of `values`. Returns a list of (notes, 4) arrays for tokens.decode.

    strength 1 = plain. Above 1, the clip is pushed further towards the asked mood: we compare what the model
    would write with and without knowing the mood, and stretch the difference. One number, or (valence, arousal).

    Give (valence, arousal), and valence decides how likely a major key is: never at 1, half the time at 5, always
    at 9. Or give a third number yourself: 9 for major, 1 for minor.
    """
    model.eval()
    device = next(model.parameters()).device
    random = torch.Generator(device=device)
    random.manual_seed(seed) if seed is not None else random.seed()
    values = torch.atleast_2d(torch.as_tensor(values, dtype=torch.float32, device=device))
    n = len(values)
    if values.shape[1] == 2:
        major = torch.rand(n, device=device, generator=random) < (values[:, 0] - 1) / 8
        values = torch.cat([values, torch.where(major, 9.0, 1.0)[:, None]], dim=1)
    push = torch.as_tensor(strength, dtype=torch.float32, device=device).expand(2) - 1
    guided = bool((push != 0).any())
    asked = values
    if guided:                                      # also without valence, and without arousal
        no_valence, no_arousal = values.clone(), values.clone()
        no_valence[:, [0, 2]], no_arousal[:, 1] = UNKNOWN, UNKNOWN
        asked = torch.cat([values, no_valence, no_arousal])
    copies = len(asked) // n
    first = [int(f) for f in FIRST]

    tokens = torch.full((n, 1), START, device=device)
    caches, seen = [[] for _ in model.blocks], 0
    clock, done = torch.zeros(n, device=device), torch.zeros(n, dtype=torch.bool, device=device)
    while not done.all() and tokens.shape[1] < 4 * 100 * seconds:       # 100 notes a second: far above real music
        if seen >= CONTEXT:                         # memory full: keep the last 120 notes and read them again
            fresh = torch.cat([tokens[:, :1], tokens[:, -(480 + (tokens.shape[1] - 1) % 4):]], dim=1)
            caches, seen = [[] for _ in model.blocks], 0
        else:
            fresh = tokens if seen == 0 else tokens[:, -1:]
        logits = model(fresh.repeat(copies, 1), asked, caches, seen)[:, -1].float()
        seen += fresh.shape[1]
        if guided:
            full, without_v, without_a = logits.log_softmax(-1).chunk(3)
            logits = full + push[0] * (full - without_v) + push[1] * (full - without_a)
        kind = (tokens.shape[1] - 1) % 4            # wait, pitch, velocity or duration
        logits = logits[:, first[kind]:first[kind] + SIZES[kind]] / temperature
        if kind == 0 and tokens.shape[1] == 1:
            choice = torch.zeros(n, dtype=torch.long, device=device)    # start at once, no silence first
        else:
            # Choose by chance, but only among the likeliest tokens that together cover top_p.
            chance, order = logits.softmax(-1).sort(descending=True)
            chance[chance.cumsum(-1) - chance > top_p] = 0
            choice = order.gather(1, torch.multinomial(chance, 1, generator=random))[:, 0]
        if kind == 0:
            clock += choice * STEP
            done |= clock >= seconds
        tokens = torch.cat([tokens, (choice + first[kind])[:, None]], dim=1)
    whole = (tokens.shape[1] - 1) // 4 * 4
    events = (tokens[:, 1:1 + whole].reshape(n, -1, 4) - torch.tensor(first, device=device)).cpu().numpy()
    # The model writes everything in C. Move each clip to a key of its own.
    home = torch.randint(-5, 7, (n,), device=device, generator=random).tolist()
    return [transpose(e[(e[:, 0].cumsum() * STEP) < seconds], h) for e, h in zip(events, home)]


def load(path, device="cpu"):
    saved = torch.load(path, map_location=device, weights_only=True)
    model = Generator(**saved["config"])
    model.load_state_dict(saved["model"])
    return model.to(device).eval()


assert SIZES[3] == len(DURATIONS)
