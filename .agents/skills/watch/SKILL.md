---
name: watch
description: Analyze YouTube URLs or local video files with the video-sum /watch workflow, including yt-dlp ingestion for YouTube, local file ingestion for common video formats, audio transcription, scene/frame extraction, visual analysis, timeline reports, and optional Obsidian export. Use when asked to watch, summarize, inspect, compare, or save a video analysis from YouTube or a local video path.
---

# Watch Video

Use the local `video-sum` project as the source of truth for video analysis.

In Codex CLI, type `$watch` to mention this skill, or run `/skills` and select Watch. `/watch` below is the video-summarizer CLI command, not a Codex CLI slash command.

## Fast_test project integration

When the active workspace is `E:\All\Acheba\Hope_2\Fast_test`, the video pipeline is a separate project at `E:\All\Zarya\Agents\video-sum`; it is not inside the workspace. Always run the command with the tool's working directory set to that path. The current workspace's `.venv` does not contain `video_summarizer`, and the CLI's `config.yaml` and `output/` paths are relative to its working directory.

For this project, run the pipeline with `--no-obsidian`, then write the curated report to `E:\All\Acheba\Hope_2\Fast_test_vault\Разбор видосов` and update its index and the agent journal according to the workspace `AGENTS.md`. Example command (set the tool working directory to the video-sum root):

```powershell
.\.venv\Scripts\python.exe -m video_summarizer /watch "https://www.youtube.com/watch?v=VIDEO_ID" --mode fast --no-obsidian

```

The pipeline's default Obsidian path is stale on this machine (`E:\All\Education\Platform` does not exist); do not rely on that default. If a raw pipeline export is specifically needed, pass `--obsidian-vault "E:\All\Acheba\Hope_2\Fast_test_vault" --obsidian-dir "Разбор видосов"` explicitly.

If the shell tool cannot set a working directory, wrap the command in `Push-Location 'E:\All\Zarya\Agents\video-sum'` and `Pop-Location` in a `finally` block. Use the `video-sum` virtual environment, not the current workspace's environment.

An API error such as HTTP 429 `credit_balance_exhausted` means the request reached the analysis service but the account has no remaining API credit; it is not a path or skill-discovery failure. Continue only with locally available subtitles/metadata and clearly state which stages did not complete.

## Workflow

1. Work from the `video-sum` project root: `E:\All\Zarya\Agents\video-sum`. Run commands with the PowerShell tool, not Git Bash: Git Bash rewrites `/watch` into a Windows path and the CLI fails with "No such command".
2. Prefer the project virtual environment: `.\.venv\Scripts\python.exe -m video_summarizer`.
3. If the user gives a YouTube URL, use it directly. If the user gives only a video title or search phrase after `/watch`, first find the most likely public YouTube URL, then continue.
4. If the user gives a local path, use that path directly and keep it quoted. Supported local video containers include `.mp4`, `.mkv`, `.webm`, `.mov`, `.avi`, `.m4v`, `.wmv`, `.flv`, `.mpeg`, `.mpg`, `.mts`, `.m2ts`, `.ts`, `.3gp`, and `.ogv`, as long as FFmpeg/ffprobe can decode them.
   - Local video transcription uses OpenAI Speech-to-Text API by default.
   - Add `--local` only when the user explicitly wants local `faster-whisper` transcription. It tries CUDA when the needed CUDA DLLs are available and falls back to CPU/int8 otherwise.
5. Run `/watch` for end-to-end analysis. For Fast_test, follow the project integration above; for other workspaces, export only to their configured vault:

```powershell
.\.venv\Scripts\python.exe -m video_summarizer /watch "https://www.youtube.com/watch?v=VIDEO_ID" --mode fast
.\.venv\Scripts\python.exe -m video_summarizer /watch "E:\Videos\lesson-recording.mkv" --mode balanced
.\.venv\Scripts\python.exe -m video_summarizer /watch "E:\Videos\lesson-recording.mkv" --mode balanced --local
```

6. Use `--resume` when rerunning an interrupted analysis.
7. Use `--no-obsidian` when the user wants only local artifacts.
8. Use `--mode lite` for YouTube videos when the user wants a cheap pass with only subtitles and one screenshot for each timestamp found in the video description. For local videos, prefer `fast` or `balanced` unless the user provides a sidecar/source of timestamps, because local files usually do not contain description chapters.
9. Use `analyze` instead of `/watch` when preserving legacy behavior is important.

## Outputs

The pipeline writes artifacts under `output/<video_id>/`, including:

- `metadata.json`
- `transcript.json`
- `scenes.json`
- `frames/`
- `visual_analysis.json`
- `timeline.json`
- `full_analysis.md`
- `run_manifest.json`

Local videos produce the same artifact set and the same Obsidian export shape as YouTube videos. Their timestamp links are plain timestamps instead of clickable YouTube links.
For local videos, audio chunks are sent to OpenAI Speech-to-Text by default. They stay on the machine during transcription only when `--local` is passed. Full non-lite analysis still uses OpenAI API for vision and final summarization.

Set the Obsidian destination explicitly for the active project; do not use the obsolete `E:\Камень\No defeat` path. For the Fast_test workspace, follow the project integration above. For other workspaces, read their instructions and pass a valid `--obsidian-vault` and `--obsidian-dir` rather than assuming this machine's default exists.

Never modify existing notes elsewhere in the vault unless the user explicitly asks.

## Validation

Run the mock path for a cheap smoke test:

```powershell
.\.venv\Scripts\python.exe -m video_summarizer /watch "https://youtu.be/mock" --mode fast --mock --no-obsidian
```

For code changes, also run:

```powershell
.\.venv\Scripts\python.exe -m pytest
```
