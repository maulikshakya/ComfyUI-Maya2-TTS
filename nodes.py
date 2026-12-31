"""ComfyUI nodes for Maya2 Native TTS. Models are downloaded on first use."""
import atexit
import json
import logging
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading

import numpy as np
import torch

import comfy.model_management as mm
import folder_paths
from comfy.utils import ProgressBar

log = logging.getLogger("Maya2TTS")
HERE = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(HERE, "worker.log")
SAMPLE_RATE = 24000

LANGUAGES = {
    "Hindi": "hi", "English": "en", "Assamese": "as", "Bengali": "bn", "Gujarati": "gu", "Kannada": "kn",
    "Malayalam": "ml", "Marathi": "mr", "Odia": "or", "Punjabi": "pa", "Tamil": "ta", "Telugu": "te",
}
SAME_LANGUAGE = "same as language"
VOICES = ["Ahana", "Vaidehi", "Malini", "Charvi", "Jahnavi", "Anirban", "Nakul", "Vasant", "Siddhant", "Satvik",
          "Abhay", "Nivedita", "Ishwari", "Ritvik", "Vrinda", "Sreekar", "Kayal", "Shaunak", "Akshat", "Tanushree"]


# folder: (Hugging Face repo, files that must be present, files to download)
MODELS = {
    "maya2-native": ("maya-research/maya2-native",
                     ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model.safetensors.index.json",
                      "maya3_config.json", "backbone/config.json", "backbone/tokenizer.json", "voices/voices.json"],
                     ["*.safetensors", "*.json", "backbone/*", "voices/*", "LICENSE"]),
    "mimi": ("kyutai/mimi", ["config.json", "model.safetensors"], ["config.json", "model.safetensors", "preprocessor_config.json"]),
    "spkrec-ecapa-voxceleb": ("speechbrain/spkrec-ecapa-voxceleb", ["embedding_model.ckpt"], ["embedding_model.ckpt", "hyperparams.yaml"]),
}
folder_paths.add_model_folder_path("maya2", os.path.join(folder_paths.models_dir, "maya2"))


def _models_dir():
    """Folder holding all three models; whatever is missing is downloaded (about 5.5 GB in total)."""
    def missing(root):
        return [m for m, (_, need, _) in MODELS.items() if not all(os.path.isfile(os.path.join(root, m, f)) for f in need)]

    root = min(folder_paths.get_folder_paths("maya2"), key=lambda p: len(missing(p)))
    for name in missing(root):
        from huggingface_hub import snapshot_download
        repo, _, files = MODELS[name]
        log.info("Maya2: downloading %s to %s", repo, os.path.join(root, name))
        snapshot_download(repo, allow_patterns=files, local_dir=os.path.join(root, name))
    return root


class Worker:
    """The Maya2 process. It is started on demand and killed to free its GPU memory."""

    def __init__(self):
        self.proc = None
        self.replies = None

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self):
        if self.running():
            return
        models_dir = _models_dir()
        # Make room on the GPU before loading.
        mm.unload_all_models()
        mm.soft_empty_cache()
        env = dict(os.environ, HF_HUB_OFFLINE="1")
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        with open(LOG_PATH, "w", encoding="utf-8") as logfile:
            self.proc = subprocess.Popen(
                [sys.executable, "-X", "utf8", os.path.join(HERE, "worker.py"), models_dir],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=logfile, env=env, encoding="utf-8",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.replies = queue.Queue()
        threading.Thread(target=self._read, args=(self.proc, self.replies), daemon=True).start()
        try:
            r = self._wait()
        except BaseException:
            self.stop()
            raise
        if not r.get("ready"):
            self.stop()
            raise RuntimeError(f"Maya2 failed to load: {r.get('error')} (details in {LOG_PATH})")
        log.info("Maya2 loaded in %ss", r["load_s"])

    @staticmethod
    def _read(proc, out):
        for line in proc.stdout:
            out.put(json.loads(line))
        out.put(None)

    def _wait(self):
        while True:
            mm.throw_exception_if_processing_interrupted()
            try:
                r = self.replies.get(timeout=0.25)
            except queue.Empty:
                continue
            if r is None:
                raise RuntimeError(f"Maya2 stopped unexpectedly (details in {LOG_PATH})")
            return r

    def request(self, req):
        self.start()
        try:
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            r = self._wait()
        except BaseException:  # cancelled or crashed: a half-finished worker can't be reused
            self.stop()
            raise
        if not r["ok"]:
            raise RuntimeError(f"Maya2: {r['error']}")
        return r

    def stop(self):
        if self.running():
            self.proc.kill()
            self.proc.wait()
        self.proc = None


WORKER = Worker()
atexit.register(WORKER.stop)


def _controls():
    return {
        "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
        "temperature": ("FLOAT", {"default": 0.9, "min": 0.05, "max": 2.0, "step": 0.05, "tooltip": "Higher is more varied, lower is steadier."}),
        "top_k": ("INT", {"default": 64, "min": 1, "max": 2049}),
        "top_p": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 1.0, "step": 0.01}),
        "repetition_penalty": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 5.0, "step": 0.1, "tooltip": "0 turns it off. Maya2's default is 0.8."}),
        "normalize_text": ("BOOLEAN", {"default": True, "tooltip": "Read numbers, dates and currency as words."}),
        "keep_loaded": ("BOOLEAN", {"default": False, "tooltip": "On: faster next run, but Maya2 keeps its GPU memory. Off: frees it after every run."}),
    }


def _reference_inputs():
    return {
        "reference_audio": ("AUDIO", {"tooltip": "3-10 seconds of the voice to clone. Only clone voices you have permission to use."}),
        "reference_text": ("STRING", {"multiline": True, "default": "", "tooltip": "Exact words spoken in reference_audio."}),
        "reference_language": (list(LANGUAGES), {"tooltip": "Language spoken in reference_audio."}),
    }


def _reference(audio, text, language):
    if not text.strip():
        raise ValueError("Maya2: reference_text is required for cloning (the exact words in reference_audio)")
    return {"samples": audio["waveform"][0].mean(0).cpu().float().numpy(), "sr": int(audio["sample_rate"]),
            "text": text.strip(), "lang": LANGUAGES[language]}


PAUSE = re.compile(r"\[(?:pause|wait):\s*(\d+(?:\.\d+)?)\s*(ms|s)?\]", re.IGNORECASE)


def _split_pauses(text):
    """'Hello [pause:1s] there' -> ['Hello', 1.0, 'there']"""
    parts = PAUSE.split(text)
    out = [parts[0].strip()]
    for number, unit, words in zip(parts[1::3], parts[2::3], parts[3::3]):
        seconds = float(number) / (1000 if (unit or "").lower() == "ms" else 1)
        if seconds > 60:
            raise ValueError("Maya2: a pause can be at most 60 seconds")
        out += [seconds, words.strip()]
    if not any(isinstance(p, str) and p for p in out):
        raise ValueError("Maya2: text is empty")
    return [p for p in out if p]


def _speak(lines, language, seed, temperature, top_k, top_p, repetition_penalty, normalize_text, keep_loaded):
    """lines: [(text, built-in voice name or _reference() dict)] -> one waveform per line."""
    lines = [(_split_pauses(text), voice) for text, voice in lines]
    bar = ProgressBar(sum(isinstance(p, str) for parts, _ in lines for p in parts))
    out = []
    try:
        with tempfile.TemporaryDirectory(prefix="maya2_") as tmp:
            for parts, voice in lines:
                req = {"lang": LANGUAGES[language], "seed": seed, "temperature": temperature, "top_k": top_k, "top_p": top_p,
                       "repetition_penalty": repetition_penalty, "normalize": normalize_text, "out_path": os.path.join(tmp, "out.npy")}
                if isinstance(voice, dict):
                    req.update(ref_path=os.path.join(tmp, "ref.npy"), ref_sr=voice["sr"], ref_text=voice["text"], ref_lang=voice["lang"])
                    np.save(req["ref_path"], voice["samples"])
                else:
                    req["voice"] = voice
                wavs = []
                for part in parts:
                    if isinstance(part, float):
                        wavs.append(np.zeros(int(part * SAMPLE_RATE), np.float32))
                        continue
                    r = WORKER.request({**req, "text": part})
                    wav = np.load(req["out_path"])
                    if wav.size == 0:
                        raise RuntimeError("Maya2 returned no audio; try another seed")
                    log.info("Maya2: %ss of audio in %ss (peak %s GB)", r["audio_s"], r["gen_s"], r["vram_gb"])
                    wavs.append(wav)
                    bar.update(1)
                out.append(np.concatenate(wavs))
    finally:
        if not keep_loaded:
            WORKER.stop()
    return out


def _audio(wav):
    return ({"waveform": torch.from_numpy(wav)[None, None], "sample_rate": SAMPLE_RATE},)


def _parse_script(script, names):
    """'Name: words' lines -> [(name, words)]. A line without a name continues the previous speaker."""
    known = {n.lower(): n for n in names}
    lines = []
    for raw in filter(None, (x.strip() for x in script.splitlines())):
        head, colon, rest = raw.partition(":")
        name = known.get(head.strip().lower()) if colon else None
        if name:
            lines.append([name, rest.strip()])
        elif colon and len(head) <= 40 and rest.startswith(" ") and not head[-1:].isdigit():
            raise ValueError(f"Maya2: unknown speaker '{head.strip()}'. Use a built-in voice or a connected speaker: {', '.join(names)}")
        elif lines:
            lines[-1][1] = f"{lines[-1][1]} {raw}".strip()
        else:
            raise ValueError("Maya2: start each line with a speaker, for example 'Ahana: नमस्ते!'")
    if not lines:
        raise ValueError("Maya2: script is empty")
    for name, words in lines:
        if not words:
            raise ValueError(f"Maya2: a line for '{name}' has no words")
    return lines


class Maya2TTS:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "text": ("STRING", {"multiline": True, "default": "नमस्ते, आप कैसे हैं?"}),
            "language": (list(LANGUAGES), {"tooltip": "Language of the text."}),
            "voice": (VOICES,),
            **_controls(),
        }}

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate"
    CATEGORY = "audio/Maya2"
    DESCRIPTION = "Text to speech with a built-in voice, in English and 11 Indian languages."

    def generate(self, text, language, voice, **controls):
        return _audio(_speak([(text, voice)], language, **controls)[0])


class Maya2VoiceClone:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "text": ("STRING", {"multiline": True, "default": "नमस्ते, आप कैसे हैं?"}),
            "language": (list(LANGUAGES), {"tooltip": "Language of the text. It can differ from the reference."}),
            **_reference_inputs(),
            **_controls(),
        }}

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate"
    CATEGORY = "audio/Maya2"
    DESCRIPTION = "Text to speech in a voice cloned from a short clip."

    def generate(self, text, language, reference_audio, reference_text, reference_language, **controls):
        voice = _reference(reference_audio, reference_text, reference_language)
        return _audio(_speak([(text, voice)], language, **controls)[0])


class Maya2Speaker:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"name": ("STRING", {"default": "Sita", "tooltip": "Name to use for this voice in the dialogue script."}), **_reference_inputs()},
            "optional": {"speakers": ("MAYA2_SPEAKERS", {"tooltip": "Connect another Maya2 Speaker to add more voices."})},
        }

    RETURN_TYPES = ("MAYA2_SPEAKERS",)
    RETURN_NAMES = ("speakers",)
    FUNCTION = "add"
    CATEGORY = "audio/Maya2"
    DESCRIPTION = "A cloned voice for Maya2 Dialogue. Built-in voices don't need this node."

    def add(self, name, reference_audio, reference_text, reference_language, speakers=None):
        name = name.strip()
        if not name or ":" in name:
            raise ValueError("Maya2: a speaker name can't be empty or contain ':'")
        return ({**(speakers or {}), name: _reference(reference_audio, reference_text, reference_language)},)


class Maya2Dialogue:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "script": ("STRING", {"multiline": True, "default": "Ahana: नमस्ते! आप कैसे हैं?\nNakul: मैं ठीक हूँ, धन्यवाद।", "tooltip": "One 'Name: words' line per turn, using built-in voice names or connected speakers."}),
                "language": (list(LANGUAGES), {"tooltip": "Language of the script."}),
                "pause_seconds": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 5.0, "step": 0.05, "tooltip": "Silence between turns."}),
                **_controls(),
            },
            "optional": {"speakers": ("MAYA2_SPEAKERS", {"tooltip": "Cloned voices from Maya2 Speaker."})},
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate"
    CATEGORY = "audio/Maya2"
    DESCRIPTION = "A conversation between several voices, from a 'Name: words' script."

    def generate(self, script, language, pause_seconds, speakers=None, **controls):
        voices = {**{v: v for v in VOICES}, **(speakers or {})}
        turns = _parse_script(script, list(voices))
        wavs = _speak([(words, voices[name]) for name, words in turns], language, **controls)
        gap = np.zeros(int(pause_seconds * SAMPLE_RATE), np.float32)
        return _audio(np.concatenate([part for wav in wavs for part in (wav, gap)][:-1]))


class Maya2FreeMemory:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"audio": ("AUDIO",)}}

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "free"
    CATEGORY = "audio/Maya2"
    DESCRIPTION = "Frees Maya2's GPU memory at this point of the workflow and passes the audio through. Useful with keep_loaded on."

    def free(self, audio):
        WORKER.stop()
        return (audio,)


NODE_CLASS_MAPPINGS = {
    "Maya2TTS": Maya2TTS,
    "Maya2VoiceClone": Maya2VoiceClone,
    "Maya2Dialogue": Maya2Dialogue,
    "Maya2Speaker": Maya2Speaker,
    "Maya2FreeMemory": Maya2FreeMemory,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Maya2TTS": "Maya2 TTS",
    "Maya2VoiceClone": "Maya2 Voice Clone",
    "Maya2Dialogue": "Maya2 Dialogue",
    "Maya2Speaker": "Maya2 Speaker",
    "Maya2FreeMemory": "Maya2 Free Memory",
}
