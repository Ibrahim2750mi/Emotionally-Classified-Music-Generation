"""Gradio demo. Run: python app.py"""
import gradio as gr
import numpy as np

from generator import MoodGenerator

generator = MoodGenerator()


def make_music(valence, arousal, seconds, style):
    prompt, clips = generator.generate(valence, arousal, seconds, style=style)
    best = clips[0]
    audio = (generator.sample_rate, (best["audio"] * 32767).astype(np.int16))
    table = [[n, round(c["valence"], 2), round(c["arousal"], 2), round(c["distance"], 2)]
             for n, c in enumerate(clips, 1)]
    return audio, prompt, table


demo = gr.Interface(
    fn=make_music,
    inputs=[
        gr.Slider(-1, 1, value=0.6, step=0.1, label="Valence (sad to happy)"),
        gr.Slider(-1, 1, value=0.6, step=0.1, label="Arousal (calm to energetic)"),
        gr.Slider(5, 15, value=8, step=1, label="Length in seconds"),
        gr.Dropdown(["instrumental", "piano", "orchestral", "electronic", "acoustic guitar"],
                    value="instrumental", label="Style"),
    ],
    outputs=[
        gr.Audio(label="Closest match"),
        gr.Textbox(label="Prompt sent to MusicGen"),
        gr.Dataframe(headers=["rank", "valence", "arousal", "distance from target"],
                     label="Classifier scores for all candidates"),
    ],
    title="Emotionally Classified Music Generation",
    description="Pick a mood. Three clips are generated and the classifier keeps the closest.",
)

if __name__ == "__main__":
    demo.launch(share=True)
