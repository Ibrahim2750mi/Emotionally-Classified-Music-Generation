import pretty_midi

# 0-127 note on, 128-255 note off, 256-355 time shift, 356-387 velocity
STEP, BOS = 0.01, 388
VOCAB = 389

def encode(path):
    events = []
    for inst in pretty_midi.PrettyMIDI(path).instruments:
        for n in inst.notes:
            events.append((n.start, 1, n.pitch, n.velocity))
            events.append((n.end, 0, n.pitch, 0))
    out, now = [BOS], None
    for t, on, pitch, vel in sorted(events):
        tick = round(t / STEP)
        now = tick if now is None else now
        while tick > now:
            shift = min(tick - now, 100)
            out.append(255 + shift)
            now += shift
        if on:
            out += [356 + vel // 4, pitch]
        else:
            out.append(128 + pitch)
    return out

def decode(tokens, path):
    pm, inst = pretty_midi.PrettyMIDI(), pretty_midi.Instrument(program=0)
    t, vel, active = 0.0, 80, {}
    def close(pitch):
        if pitch in active:
            start, v = active.pop(pitch)
            if t > start:
                inst.notes.append(pretty_midi.Note(v, pitch, start, t))
    for k in tokens:
        if k < 128:
            close(k)
            active[k] = (t, vel)
        elif k < 256:
            close(k - 128)
        elif k < 356:
            t += (k - 255) * STEP
        elif k < 388:
            vel = max(1, (k - 356) * 4 + 2)
    for p in list(active):
        close(p)
    pm.instruments.append(inst)
    pm.write(path)