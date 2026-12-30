# Music generation | Timeline

| Date | What I worked on |
| --- | --- |
| 24 Dec 2026 | Wrote the proposal and set up Python and librosa. I started with a simple test to see how much of a recording I could get back from a mel spectrogram. |
| 26 Dec 2026 | Compared NNLS and KL on 13 files. I tried different FFT sizes, hops, mel bands and iteration counts. I settled on cached NNLS with 16 updates and 32 Griffin–Lim steps. |
| 27 Dec 2026 | Set up DEAM and practised selecting rows and columns in pandas. I split 1,802 song IDs into 1,444 training, 150 validation, 150 test and 58 long test songs. |
| 29 Dec 2026 | Generated the five-second clips, averaged the valence and arousal labels and saved the mel array. Nine short recordings lost their last clip, leaving 17,675 rows in the CSV. |
| 30 Dec 2026 | Organised the split and clip CSVs for GitHub. I checked the split counts and the row order, and kept the recordings and large mel array local. |
