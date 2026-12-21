import os
from gtts import gTTS
from translations import TRANSLATIONS

def say(word, lang="en", out_dir="assets"):
    """word = cleaned label (e.g. 'Thank you'); lang = en / hi / te. Returns the mp3 path."""
    os.makedirs(out_dir, exist_ok=True)
    text = TRANSLATIONS[word][lang]
    path = os.path.join(out_dir, f"{word.replace(' ', '_')}_{lang}.mp3")
    gTTS(text=text, lang=lang).save(path)
    return path

if __name__ == "__main__":
    for lang in ["en", "hi", "te"]:
        print(lang, "->", say("Thank you", lang))
