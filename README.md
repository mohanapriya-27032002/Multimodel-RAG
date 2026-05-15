# Multimodel_rag — Build & Run Instructions (Windows PowerShell)

This project extracts images, audio, and text from a YouTube video using moviepy, pytube, and speech_recognition.

Prerequisites
- Python 3.10+ (3.11 recommended)
- FFmpeg installed and on PATH (moviepy requires it)
- Optional: Git, Virtualenv or venv

Steps
1. Open PowerShell and navigate to the project folder:

```powershell
cd C:\testing_LLM
```

2. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Upgrade pip and install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

4. Set your OpenAI API key (if used by the project). In this repo the key is read from the `OPENAI_API_KEY` environment variable. For the current PowerShell session:

```powershell
$env:OPENAI_API_KEY = "sk-..."
```

To persist it, add it to your user environment variables via Windows settings.

5. Ensure the output directories exist or update paths in `Multimodel_rag.py`.

The script currently references paths used in Colab (e.g. `/content/mixed_data/`). On Windows you should either create those folders under the root drive or edit the script to use relative paths.

Quick run (after creating folders):

```powershell
python Multimodel_rag.py
```

Notes and tips
- FFmpeg: Download a static build from https://ffmpeg.org/ and add the `bin` folder to your PATH. Verify with `ffmpeg -version` in PowerShell.
- Paths: I recommend editing `Multimodel_rag.py` to use relative paths so it works on Windows. Example change: `output_folder = "mixed_data"` and `output_video_path = "video_data"`.
- If you want, I can update `Multimodel_rag.py` to create required directories and use relative paths automatically, and verify it runs locally (fast smoke test). Reply to approve.

Files added
- `requirements.txt` — Python dependencies for pip
- `README.md` — This file

Completion
Run the steps above to prepare the environment and run the script. If you'd like, I can apply the optional code fixes (create directories, make paths relative) and run a quick test.
