import sys, json
sys.path.insert(0, "src")
import numpy as np
import gradio as gr
from extract_keypoints import video_to_keypoints
from normalize import normalize_keypoints
from augment import mirror
from predict import load_model, predict
from speak import say
from translations import TRANSLATIONS

MODEL_NAME = sys.argv[1] if len(sys.argv) > 1 else "transformer"
words = json.load(open("data/words.json"))
model = load_model(MODEL_NAME, len(words))
LANGS = {"English": "en", "Hindi": "hi", "Telugu": "te"}

def recognise(video_path, language):
    if video_path is None:
        return "Please record or upload a sign first.", None
    raw = video_to_keypoints(video_path)
    if (np.abs(raw).sum(axis=1) > 0).sum() < 10:
        return "I could not see your hands. Please sign again, closer to the camera.", None

    best_w, best_c = None, 0.0
    for arr in (raw, mirror(raw)):   # as-is and mirrored, keep the more confident
        w, c = predict(model, normalize_keypoints(arr), words)
        if c > best_c:
            best_w, best_c = w, c

    if best_w is None:
        return f"Not sure, please sign again (confidence {best_c*100:.0f}%)", None

    lang = LANGS[language]
    spoken = TRANSLATIONS[best_w][lang]
    try:
        audio = say(best_w, lang)
    except Exception as e:
        return f"{best_w} -> {spoken} ({best_c*100:.0f}%)  [voice failed: {e}]", None
    return f"{best_w} -> {spoken}  ({best_c*100:.0f}% sure)", audio

with gr.Blocks(title="SignSetu") as demo:
    gr.Markdown("# SignSetu\nSign one ISL word (hold it for about 2 seconds). Only hand landmarks are processed, never your face.")
    video = gr.Video(sources=["webcam", "upload"], label="Your sign")
    lang = gr.Dropdown(list(LANGS), value="English", label="Speak in")
    btn = gr.Button("Recognise")
    out_text = gr.Textbox(label="Result")
    out_audio = gr.Audio(label="Voice", type="filepath")
    btn.click(recognise, [video, lang], [out_text, out_audio])

demo.launch()
