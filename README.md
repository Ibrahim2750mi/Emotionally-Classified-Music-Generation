# Emotionally Classified Music Generation

Music carries emotion. This project uses deep learning to recognise the emotion in a piece of music, and to generate short clips (5–15 seconds) that match a chosen mood.

Emotion is described with two numbers:

- **Valence:** how negative or positive the music feels
- **Arousal:** how calm or energetic it feels

For example, happy music has high valence and high arousal, while sad music is low in both.

The project brings together audio signal processing and generative deep learning. Songs are turned into mel spectrograms, which are pictures of how the frequencies in a sound change over time. A model can then learn how those patterns relate to emotion. The songs and their emotion ratings come from the [DEAM dataset](https://cvml.unige.ch/databases/DEAM/).

## Current status

I am currently studying audio processing features through Valerio Velardo's [Audio Signal Processing for Machine Learning](https://www.youtube.com/playlist?list=PL-wATfeyAMNqIee7cH3q1bh4QJFAaeNv0) playlist.
