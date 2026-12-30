# Music generation | Decision log

- Matched playback volume before comparing NNLS and KL because peak scaling made one clip 13 dB louder.
- Kept 384 mel bands because 512 added 33% more data for a small improvement in reconstruction.
- Used 44.1 kHz mono, a 4096-point FFT and a 1024-sample hop to keep enough detail in each clip.
- Chose cached NNLS with 16 updates because it matched tuned KL’s speed and had slightly lower average spectrum error.
- Batched the FFTs and kept 32 Griffin–Lim steps because cutting the count to 16 increased reconstruction error.
- Split by song before cutting clips to keep overlapping audio out of different splits.
- Reserved the 58 longer recordings for a separate test so they wouldn’t dominate the scores.
- Started at 15 seconds and averaged ten readings each for valence and arousal per five-second clip.
- Used a 2.5-second stride for training and a five-second stride for validation and testing to avoid overlap during evaluation.
- Skipped nine incomplete clips and wrote each spectrogram to disk at its matching CSV row index.
I wrote the code myself, then used ChatGPT, Codex and Claude to fix bugs, fine-tune it, try different parameters and compare the results.
