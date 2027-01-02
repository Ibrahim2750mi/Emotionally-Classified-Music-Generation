"""Week 4: the demo. Choose valence and arousal, get a piano clip, see its notes and how the piano scorer rates it.

Run from the project root, then open http://127.0.0.1:7860
    python src/app.py

Needs models/generator_mood.pt and models/piano_scorer.joblib (see README, Week 3).
"""
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np
import torch

from generate import write_best
from generator import load
from piano import RATE, render
from tokens import decode

MODELS = Path(__file__).parents[1] / "models"
TRIES = 8               # clips written per request; the best match is kept
# One colour per corner of the mood map. The page takes its accent colour from the chosen point.
TENSE, HAPPY, SAD, CALM = (176, 36, 62), (222, 142, 14), (52, 70, 150), (30, 132, 118)

CSS = """
body, gradio-app, .gradio-container {background: #e9ecef !important; color: #1b1f27}
.gradio-container {width: 100%; max-width: 1120px !important; margin: auto}
.gradio-container main {width: 100%; max-width: none !important}
#title h1 {font-size: 2.3rem; font-weight: 700; letter-spacing: -.025em; line-height: 1.1; margin: 1.4rem 0 .3rem}
#title p {font-size: 1.05rem; color: #4c5462; margin: 0 0 1rem; max-width: 60ch}
#panel, #result {background: #fbfcfd; border-radius: 14px; padding: 20px; gap: 16px; align-self: stretch}
#go {font-size: 1.05rem; min-height: 50px; border-radius: 10px; background: #1b1f27; color: #fff; border: 0}
#go:hover {background: #333a47}
#panel .form {border: 0; background: none; box-shadow: none} .html-container {padding: 0 !important}
#panel .form > .block {padding-left: 0 !important; padding-right: 0 !important; background: none}
#result table {width: 100%; margin: 14px 0 0; border-collapse: collapse; border: 0 !important}
#result tr {border: 0 !important}
#result :is(th, td) {border: 0 !important; border-top: 1px solid #dde2e8 !important; padding: 8px 0 !important; font-family: var(--font) !important; text-align: right}
#result :is(th, td):first-child {text-align: left; font-weight: 500}
#result tr:first-child :is(th, td) {border-top: 0 !important; color: #4c5462; font-weight: 400}
button:focus-visible, input:focus-visible {outline: 3px solid #346df0 !important; outline-offset: 2px}
"""

MAP = """
<div class="map" role="img" aria-label="Mood map. Valence ${value.valence}, arousal ${value.arousal}. Use the sliders to change them.">
  <b style="left:12px;top:10px">Tense</b><b style="right:12px;top:10px">Happy</b>
  <b style="left:12px;bottom:10px">Sad</b><b style="right:12px;bottom:10px">Calm</b>
  <i class="v"></i><i class="h"></i>
  ${value.scored ? `<span class="scored" style="left:${(value.scored[0] - 1) * 12.5}%;bottom:${(value.scored[1] - 1) * 12.5}%"></span>` : ''}
  <span class="asked" style="left:${(value.valence - 1) * 12.5}%;bottom:${(value.arousal - 1) * 12.5}%"></span>
</div>
<p class="key"><span><u class="a"></u>You ask</span><span><u class="s"></u>Scorer hears</span></p>
"""

MAP_CSS = """
.map {position: relative; width: 100%; aspect-ratio: 1.25; border-radius: 10px; cursor: crosshair; touch-action: none; user-select: none;
  background: radial-gradient(circle at 0 0, rgb(176,36,62), transparent 72%), radial-gradient(circle at 100% 0, rgb(222,142,14), transparent 72%),
  radial-gradient(circle at 0 100%, rgb(52,70,150), transparent 72%), radial-gradient(circle at 100% 100%, rgb(30,132,118), transparent 72%), #8b8790}
.map b {position: absolute; color: #fff; font-weight: 600; font-size: .95rem; pointer-events: none; text-shadow: 0 1px 3px rgb(0 0 0 / .45)}
.map i {position: absolute; background: rgb(255 255 255 / .35); pointer-events: none}
.map i.v {left: 50%; top: 0; bottom: 0; width: 1px} .map i.h {top: 50%; left: 0; right: 0; height: 1px}
.map span {position: absolute; transform: translate(-50%, 50%); border-radius: 50%; pointer-events: none; box-sizing: border-box}
.map .asked {width: 24px; height: 24px; background: #fff; border: 5px solid #1b1f27; box-shadow: 0 2px 8px rgb(0 0 0 / .4)}
.map .scored {width: 42px; height: 42px; border: 3px dashed #fff}
.key {display: flex; gap: 18px; margin: 10px 0 0; font-size: .88rem; color: #4c5462}
.key span {display: flex; align-items: center; gap: 7px}
.key u {width: 13px; height: 13px; border-radius: 50%; box-sizing: border-box}
.key .a {background: #fff; border: 3px solid #1b1f27} .key .s {border: 2px dashed #4c5462}
"""

# Click or drag on the map. The listeners sit on the outer element, which stays when the map is drawn again.
MAP_JS = """
let held = false;
const step = x => Math.min(9, Math.max(1, Math.round((1 + 8 * x) * 2) / 2));
const move = e => {
  const r = element.querySelector('.map').getBoundingClientRect();
  props.value = {valence: step((e.clientX - r.left) / r.width), arousal: step((r.bottom - e.clientY) / r.height), scored: null};
  trigger('input');
};
element.addEventListener('pointerdown', e => { if (e.target.closest('.map')) { held = true; move(e); } });
window.addEventListener('pointermove', e => { if (held) move(e); });
window.addEventListener('pointerup', () => { held = false; });
"""

EMPTY = """<div style="min-height:430px;display:grid;place-content:center;text-align:center;color:#4c5462">
<p style="font-size:1.25rem;font-weight:600;color:#1b1f27;margin:0 0 6px">Your clip will appear here</p>
<p style="margin:0">Pick a point on the map, then press Write a clip.</p></div>"""


def colour(valence, arousal):
    """Mix the four corner colours by how close the point is to each corner."""
    v, a = (valence - 1) / 8, (arousal - 1) / 8
    mixed = (1 - v) * a * np.array(TENSE) + v * a * np.array(HAPPY) + (1 - v) * (1 - a) * np.array(SAD) + v * (1 - a) * np.array(CALM)
    return "rgb({},{},{})".format(*mixed.astype(int))


def mood(valence, arousal):
    """A name for display only. The generator never sees it."""
    if abs(valence - 5) < 1 and abs(arousal - 5) < 1:
        return "In between"
    return (("Sad", "Tense"), ("Calm", "Happy"))[valence >= 5][arousal >= 5]


def picture(notes, seconds, valence, arousal, scores):
    """Result card: the notes as a piano roll, and asked against scored. Harder key presses are darker."""
    low = min(n.pitch for n in notes) - 2
    height = max(n.pitch for n in notes) + 3 - low
    ink = colour(valence, arousal)
    lines = "".join(f'<rect x="{s * 100}" width="1" height="{height * 10}" fill="#d9dee4"/>' for s in range(1, int(np.ceil(seconds))))
    bars = "".join(f'<rect x="{n.start * 100:.0f}" y="{(height - 1 - n.pitch + low) * 10}" rx="3" height="9" '
                   f'width="{max(6, (min(n.end, seconds) - n.start) * 100):.0f}" opacity="{0.35 + 0.65 * n.velocity / 127:.2f}"/>'
                   for n in notes)
    row = lambda name, asked, got: f"<tr><th>{name}</th><td>{asked:g}</td><td>{got:.1f}</td></tr>"
    return f"""<div style="border-top:6px solid {ink};padding-top:14px">
<h2 style="font-size:1.7rem;font-weight:700;letter-spacing:-.02em;margin:0">{mood(valence, arousal)}</h2>
<p style="margin:2px 0 14px;color:#4c5462">{len(notes)} notes in {seconds:g} seconds. Each bar is one note: higher is a higher key, darker is played harder.</p>
<svg role="img" aria-label="Piano roll of the clip" viewBox="0 0 {seconds * 100:.0f} {height * 10}" preserveAspectRatio="none"
 style="width:100%;height:210px;background:#eef1f4;border-radius:8px;display:block">{lines}<g fill="{ink}">{bars}</g></svg>
<table><tr><td></td><th>You asked</th><th>Scorer hears</th></tr>
{row("Valence", valence, scores[0])}{row("Arousal", arousal, scores[1])}</table></div>"""


def compose(valence, arousal, seconds):
    events, scores = write_best(model, valence, arousal, seconds, 1.0, tries=TRIES)
    midi = decode(events, seconds)
    path = Path(tempfile.mkdtemp()) / f"piano_v{valence:g}_a{arousal:g}.mid"
    midi.write(str(path))
    point = {"valence": valence, "arousal": arousal, "scored": [round(float(s), 2) for s in scores]}
    sound = (np.clip(render(midi), -1, 1) * 32767).astype(np.int16)
    return (point, picture(midi.instruments[0].notes, seconds, valence, arousal, scores),
            gr.Audio((RATE, sound), visible=True), gr.DownloadButton(value=str(path), visible=True))


with gr.Blocks(title="Piano from two numbers") as app:
    gr.HTML("<h1>Two numbers in, piano music out</h1><p>Choose how positive and how energetic the music should feel. "
            "A small Transformer writes a new clip, note by note.</p>", elem_id="title")
    with gr.Row():
        with gr.Column(scale=5, min_width=320, elem_id="panel"):
            plane = gr.HTML({"valence": 7, "arousal": 7, "scored": None}, html_template=MAP, css_template=MAP_CSS, js_on_load=MAP_JS)
            valence = gr.Slider(1, 9, 7, step=0.5, label="Valence", info="1 is negative, 9 is positive")
            arousal = gr.Slider(1, 9, 7, step=0.5, label="Arousal", info="1 is calm, 9 is energetic")
            seconds = gr.Slider(5, 15, 10, step=1, label="Length in seconds")
            button = gr.Button("Write a clip", elem_id="go")
        with gr.Column(scale=6, min_width=320, elem_id="result"):
            card = gr.HTML(EMPTY)
            audio = gr.Audio(label="Listen", visible=False, interactive=False, autoplay=True, buttons=["download"],
                             waveform_options={"waveform_color": "#b4bcc8", "waveform_progress_color": "#1b1f27"})
            download = gr.DownloadButton("Download the notes (MIDI)", visible=False)
    gr.HTML(f"<p style='color:#4c5462;font-size:.9rem;max-width:80ch'>Each time, the generator writes {TRIES} clips and keeps the one "
            "that the piano scorer places closest to your numbers. The scorer is a program, not a listener: trust your own ears.</p>")

    for slider in (valence, arousal):
        slider.input(None, [valence, arousal], plane, js="(v, a) => ({valence: v, arousal: a, scored: null})")
    plane.input(None, plane, [valence, arousal], js="m => [m.valence, m.arousal]")
    button.click(compose, [valence, arousal, seconds], [plane, card, audio, download], show_progress_on=card)

if __name__ == "__main__":
    for file in ("generator_mood.pt", "piano_scorer.joblib"):
        if not (MODELS / file).exists():
            raise SystemExit(f"models/{file} is missing. The README (Week 3) explains how to make it.")
    model = load(MODELS / "generator_mood.pt", "cuda" if torch.cuda.is_available() else "cpu")
    font = [gr.themes.GoogleFont("Schibsted Grotesk"), "system-ui", "sans-serif"]
    app.launch(css=CSS, theme=gr.themes.Base(primary_hue="slate", neutral_hue="slate", font=font),
               js="() => document.body.classList.remove('dark')")       # designed for light only
