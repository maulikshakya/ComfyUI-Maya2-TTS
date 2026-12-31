"""Runs the Maya2 engine in a child process, using ComfyUI's own Python.

A separate process keeps the engine's global PyTorch settings and module names away from ComfyUI and other nodes,
and lets all of its GPU memory be freed by ending it. One JSON request per stdin line, one JSON reply per stdout line.
It exits when stdin closes, so it never outlives ComfyUI.
"""
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "engine"))

# Keep the real stdout for replies; anything libraries print goes to stderr (the log).
replies = os.fdopen(os.dup(1), "w", encoding="utf-8")
os.dup2(2, 1)


def reply(obj):
    replies.write(json.dumps(obj) + "\n")
    replies.flush()


def support_transformers_4():
    """The model's config files are in transformers 5 format. Version 4 can't find the tokenizer class, and silently
    uses the wrong rope_theta (10000 instead of 1000000), which makes the speech skip words."""
    import transformers
    if int(transformers.__version__.split(".")[0]) >= 5:
        return
    import tts.model.backbone as backbone
    backbone.AutoTokenizer = transformers.PreTrainedTokenizerFast
    original = transformers.AutoConfig.from_pretrained

    def from_pretrained(path, *args, **kwargs):
        cfg = original(path, *args, **kwargs)
        with open(os.path.join(str(path), "config.json"), encoding="utf-8") as f:
            theta = (json.load(f).get("rope_parameters") or {}).get("rope_theta")
        if theta:
            cfg.rope_theta = theta
        return cfg

    transformers.AutoConfig.from_pretrained = from_pretrained


def main():
    import numpy as np
    import torch
    support_transformers_4()
    from maya3 import Maya3TTS

    models = sys.argv[1]
    os.environ["MAYA3_MIMI_DIR"] = os.path.join(models, "mimi")
    os.environ["MAYA3_ECAPA_DIR"] = os.path.join(models, "spkrec-ecapa-voxceleb")
    t = time.time()
    # One voice at a time: skipping graph capture cuts loading from ~43 s to ~11 s with about the same speed.
    tts = Maya3TTS.from_pretrained(os.path.join(models, "maya2-native"), max_seats=1, use_graphs=False, max_inline_rows=64)
    reply({"ready": True, "load_s": round(time.time() - t, 1)})
    for line in sys.stdin:
        try:
            r = json.loads(line)
            if r.get("ref_path"):
                kw = {"ref_audio": (np.load(r["ref_path"]), r["ref_sr"]), "ref_text": r["ref_text"], "ref_lang": r["ref_lang"]}
            else:
                kw = {"voice": r["voice"]}
            t = time.time()
            wav, info = tts.generate(r["text"], lang=r["lang"], normalize=r["normalize"], seed=r["seed"],
                                     temperature=r["temperature"], top_k=r["top_k"], top_p=r["top_p"],
                                     repetition_penalty=r["repetition_penalty"], return_info=True, **kw)
            np.save(r["out_path"], wav)
            reply({"ok": True, "gen_s": round(time.time() - t, 2), "audio_s": round(len(wav) / 24000, 2),
                   "reason": str(info.get("reason")), "vram_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2)})
        except Exception as e:
            traceback.print_exc()
            reply({"ok": False, "error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        traceback.print_exc()
        reply({"ok": False, "error": f"{type(e).__name__}: {e}"})
        os._exit(1)
    os._exit(0)
