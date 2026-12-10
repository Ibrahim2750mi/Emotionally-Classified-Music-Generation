# My proposed approach

I'm still new to music generation, so this is an early plan and it will probably change as I learn more.

## What I want to build
A system that generates music for a chosen emotion, like happy, sad or calm. The part that interests me most is how to make the emotion actually show up in the music, rather than just attaching a label to it.

## My rough plan
1. Find a dataset where the music is already labeled with emotions. I've seen EMOPIA mentioned, so I'll start by looking at that.
2. Train a simple classifier that predicts the emotion of a clip. This is a good first step because I can check whether it works before moving on.
3. Build a generation model that takes an emotion as input.
4. Run the generated music through the classifier to see if it comes out as the emotion I asked for.

## Things I haven't figured out yet
- Whether to work with MIDI or raw audio. MIDI looks easier to start with.
- Which model to use for generation.
- How to judge the results fairly, since "sounds happy" is partly subjective.

## Next steps
Read up on EMOPIA, get the classifier working, and then update this README with a more concrete method.
