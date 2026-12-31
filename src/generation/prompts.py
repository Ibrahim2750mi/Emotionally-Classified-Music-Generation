GENRE_CONFIG = {
    "electronic": {
        "high": "punchy electronic drums, energetic synthesizers and driving electronic bass",
        "mid": "layered synthesizers, electronic bass and a steady rhythmic groove",
        "low": "soft atmospheric synthesizer pads, gentle electric piano and smooth ambient textures",
    },
    "classical": {
        "high": "powerful orchestral strings, energetic violins, brass and orchestral percussion",
        "mid": "expressive piano, strings and chamber orchestra",
        "low": "delicate solo piano, soft strings and gentle woodwinds",
    },
    "cinematic": {
        "high": "powerful orchestral percussion, dramatic brass and fast moving strings",
        "mid": "orchestral strings and atmospheric instrumental layers",
        "low": "delicate piano, sustained strings and spacious atmospheric textures",
    },
    "acoustic": {
        "high": "rhythmic acoustic guitar, lively percussion and energetic bass",
        "mid": "acoustic guitar and light percussion",
        "low": "fingerpicked acoustic guitar and gentle piano",
    },
    "ambient": {
        "high": "pulsating synthesizers and energetic rhythmic atmospheric layers",
        "mid": "layered atmospheric soundscapes",
        "low": "slow evolving pads, gentle melodic textures and spacious soundscapes",
    },
    "rock": {
        "high": "powerful electric guitars, driving bass and energetic rock drums",
        "mid": "electric guitar, bass and steady drums",
        "low": "clean electric guitar, sustained guitar chords and soft instrumental textures",
    },
    "jazz": {
        "high": "lively piano, swinging drums, energetic brass and walking bass",
        "mid": "expressive piano, bass and brushed drums",
        "low": "gentle piano, mellow saxophone and soft upright bass",
    },
}


def build_prompt(arousal, valence, genre="electronic"):
    genre = genre.lower()

    if not (-1 <= arousal <= 1 and -1 <= valence <= 1):
        raise ValueError("Arousal and valence must be between -1 and 1.")

    if genre not in GENRE_CONFIG:
        raise ValueError(f"Unsupported genre: {genre}")

    tempo = round(120 + 60 * arousal)

    if arousal >= 0.6:
        energy = "very energetic, intense and powerful"
        rhythm = "fast driving rhythm, strong dynamic accents and dense percussion"
        intensity = "high"
    elif arousal >= 0.2:
        energy = "energetic and lively"
        rhythm = "active rhythmic movement and clear percussion"
        intensity = "high"
    elif arousal <= -0.6:
        energy = "very slow, delicate and subdued"
        rhythm = "sparse rhythm, long sustained notes, spacious phrasing and very soft dynamics"
        intensity = "low"
    elif arousal <= -0.2:
        energy = "gentle and restrained"
        rhythm = "slow rhythmic movement and soft dynamics"
        intensity = "low"
    else:
        energy = "moderate and balanced"
        rhythm = "steady rhythm and controlled dynamics"
        intensity = "mid"

    if valence >= 0.6:
        harmony = "bright major-key harmony and warm consonant chords"
    elif valence >= 0.2:
        harmony = "pleasant harmony and optimistic melodic movement"
    elif valence <= -0.6:
        harmony = "dark minor-key harmony and emotionally heavy chords"
    elif valence <= -0.2:
        harmony = "minor-key harmony and reflective melodies"
    else:
        harmony = "emotionally ambiguous harmonic movement"

    if abs(arousal) < 0.2 and abs(valence) < 0.2:
        mood = "neutral and atmospheric"
        expression = "subtle melodies and balanced emotional expression"
    elif abs(valence) < 0.2:
        mood = "energetic" if arousal > 0 else "quiet and restrained"
        expression = "expressive instrumental melodies"
    elif abs(arousal) < 0.2:
        mood = "warm and pleasant" if valence > 0 else "reflective and sombre"
        expression = "moderately paced melodic phrases"
    elif arousal > 0 and valence > 0:
        mood = "joyful, euphoric and exciting"
        expression = (
            "catchy uplifting melodies, playful rhythmic patterns, "
            "bright sparkling tones and a celebratory atmosphere"
        )
    elif arousal > 0 and valence < 0:
        mood = "aggressive, threatening and suspenseful"
        expression = (
            "harsh distorted textures, ominous bass pulses, "
            "dissonant accents, aggressive rhythmic patterns and escalating tension"
        )
    elif arousal < 0 and valence > 0:
        mood = "peaceful, comforting and relaxing"
        expression = (
            "soothing melodies, warm soft tones, gentle chord changes, "
            "a serene atmosphere and a percussion-free arrangement"
        )
    else:
        mood = "deeply sad, lonely and melancholic"
        expression = (
            "slow descending melodies, mournful instrumental phrases, "
            "expressive sustained notes and a sense of emotional loss"
        )

    instruments = GENRE_CONFIG[genre][intensity]
    prompt = (
        f"Original {mood} {genre} instrumental music. "
        f"{instruments}. "
        f"{energy}, with {rhythm}. "
        f"{harmony}. "
        f"{expression}. "
        f"Approximately {tempo} BPM. "
        f"Clear instrumental arrangement and detailed production."
    )

    return {
        "prompt": prompt,
        "tempo": tempo,
        "mood": mood,
        "energy": energy,
        "rhythm": rhythm,
        "harmony": harmony,
        "instruments": instruments,
        "genre": genre,
        "arousal": arousal,
        "valence": valence,
    }
