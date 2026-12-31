# ComfyUI-Maya2-TTS

Text to speech in English and 11 Indian languages for ComfyUI, using [Maya2 Native](https://huggingface.co/maya-research/maya2-native) by Maya Research.

This is an unofficial community node. It is not affiliated with Maya Research.

- **Languages:** Assamese, Bengali, English, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu
- **20 built-in voices**, voice cloning from a 3-10 second clip, and multi-speaker dialogue
- Reads numbers, dates and currency as words
- Runs in ComfyUI's own Python; models download on first use

## Requirements

- Windows or Linux. Tested on Windows 11; Linux is untested.
- An NVIDIA GPU with a driver that supports CUDA 12.8. GPU memory peaked at about 9.6 GB in testing, so 12 GB or more is recommended.
- About 5.5 GB of disk space for the models
- Tested with PyTorch 2.11 and `transformers` 4.57.3

## Install

**ComfyUI-Manager:** choose *Install via Git URL* and paste `https://github.com/maulikshakya/ComfyUI-Maya2-TTS`.

**Manually:** from `ComfyUI/custom_nodes`, using ComfyUI's own Python:

```
git clone https://github.com/maulikshakya/ComfyUI-Maya2-TTS
python -m pip install -r ComfyUI-Maya2-TTS/requirements.txt
```

For the Windows portable build, use `..\..\python_embeded\python.exe` in place of `python`.

Restart ComfyUI. The first run downloads the models to `ComfyUI/models/maya2`; progress shows in ComfyUI's console.

## Models

Downloaded automatically on the first run. To download them yourself, put each one in the folder shown, inside `ComfyUI/models/maya2`.

| Model | Folder | Size | License |
|---|---|---|---|
| [maya-research/maya2-native](https://huggingface.co/maya-research/maya2-native) (speech model) | `maya2-native` | 5 GB | Apache-2.0 |
| [kyutai/mimi](https://huggingface.co/kyutai/mimi) (audio codec) | `mimi` | 0.4 GB | CC-BY-4.0 |
| [speechbrain/spkrec-ecapa-voxceleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) (speaker encoder, for cloning) | `spkrec-ecapa-voxceleb` | 0.1 GB | Apache-2.0 |

## Workflows

Ready-made setups with instructions on the canvas, in `example_workflows`. They also appear in ComfyUI's template browser. They use only these nodes and ComfyUI's own.

| Workflow | What it does |
|---|---|
| **1 Text to Speech** | Reads one script in three voices, so you can compare and save them |
| **2 Voice Clone** | Clones a voice from a clip and speaks Hindi and English with it |
| **3 Dialogue** | A story with a built-in narrator and two cloned speakers |
| **4 Multilingual** | The same message in four languages, saved separately and joined |
| **5 Voiceover** | Narration mixed over background music, with a clean voice file too |

Workflows 2, 3 and 5 open with sample audio. Copy the files in `example_inputs` to `ComfyUI/input` to try them as they are, or choose your own files. The sample voices were generated with Maya2, and the music was made for this repository.

Saving uses *Save Audio (Advanced)*, which needs a ComfyUI version from June 2026 or later.

## Nodes

All are under **audio/Maya2**.

| Node | What it does |
|---|---|
| **Maya2 TTS** | Speaks text with one of the 20 built-in voices |
| **Maya2 Voice Clone** | Speaks text in a voice cloned from a 3-10 second clip. The clip can be in another language. |
| **Maya2 Dialogue** | Turns a script into a conversation between several voices |
| **Maya2 Speaker** | Adds a cloned voice, under a name you choose, to Maya2 Dialogue. Chain several for more voices. |
| **Maya2 Free Memory** | Unloads Maya2 at that point of the workflow and passes the audio through. Useful with `keep_loaded` on. |

A dialogue script has one turn per line. Built-in voice names work directly:

```
Ahana: नमस्ते! आप कैसे हैं?
Nakul: मैं ठीक हूँ, धन्यवाद।
```

Add a pause anywhere in the text with `[pause:1s]` or `[pause:500ms]`.

**Female voices:** Ahana, Vaidehi, Malini, Charvi, Jahnavi, Nivedita, Ishwari, Vrinda, Kayal, Tanushree

**Male voices:** Anirban, Nakul, Vasant, Siddhant, Satvik, Abhay, Ritvik, Sreekar, Shaunak, Akshat

| Setting | What it does |
|---|---|
| `language` | Language of the text. English words inside another language are fine. |
| `seed`, `temperature`, `top_k`, `top_p`, `repetition_penalty` | Change the reading. The defaults are Maya2's own. |
| `normalize_text` | Reads numbers, dates and currency as words |
| `keep_loaded` | On: later runs skip loading, but the GPU memory stays in use. Off: it is freed after each run. |
| `reference_text` | The exact words spoken in the reference clip |

On an RTX 5060 Ti 16 GB, loading takes about 12 seconds and 40 seconds of speech takes about 11 seconds.

Only clone voices you have permission to use, and tell listeners when speech is AI-generated.

## Problems

If a run fails, look in `worker.log` in this folder, and include it when you open an issue.

## Licenses

This node is Apache-2.0. `engine/` is the unmodified inference code from [maya2-native](https://github.com/MayaResearch/maya2-native) (Apache-2.0).

It downloads, and does not include:

- [Maya2 Native](https://huggingface.co/maya-research/maya2-native) model: Apache-2.0
- [Kyutai Mimi](https://huggingface.co/kyutai/mimi) audio codec: CC-BY-4.0
- [SpeechBrain ECAPA-TDNN](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) speaker encoder: Apache-2.0
