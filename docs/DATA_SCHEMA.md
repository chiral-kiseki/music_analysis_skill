# Unified Data Schema (`project.json`)

`project.json` is the single source of truth shared between the **Python audio analyzer** (`analyzer/music_analyzer/schema.py`) and the **Remotion video renderer** (`renderer/src/types/project.ts`).

## Top-Level Structure

```json
{
  "schemaVersion": "1.0.0",
  "meta": {
    "slug": "song_slug",
    "title": "歌曲名",
    "artist": "歌手 / 乐队",
    "subtitle": "副标题 / 分析切入点（如：为什么越听越急？）",
    "durationSec": 240.0,
    "fps": 60,
    "width": 1920,
    "height": 1080,
    "bpm": 125.0,
    "timeSignature": [4, 4],
    "keySignature": "E major",
    "beatOffsetSec": 0.0
  },
  "audio": {
    "fullMix": "stems/mix_48k.wav",
    "stems": {
      "vocals": "stems/vocals.wav",
      "drums": "stems/drums.wav",
      "bass": "stems/bass.wav",
      "guitar": "stems/guitar.wav",
      "piano": "stems/piano.wav",
      "other": "stems/other.wav"
    },
    "audioCues": [
      {
        "id": "cue-solo-drums",
        "startSec": 12.0,
        "endSec": 20.0,
        "label": "Solo 鼓组 + 贝斯",
        "solo": ["drums", "bass"],
        "mute": [],
        "backgroundGain": 0.12,
        "fadeSec": 0.25
      }
    ],
    "excerpts": [
      {
        "id": "excerpt-piano-slow",
        "sourceStartSec": 32.0,
        "sourceEndSec": 38.0,
        "playbackRate": 0.75,
        "solo": ["piano"],
        "label": "0.75× 慢放拆解钢琴抢拍"
      }
    ]
  },
  "sections": [],
  "commentary": [],
  "lyrics": [],
  "chords": [],
  "rhythmPatterns": [],
  "staffEvents": [],
  "drumHits": [],
  "stemActivity": []
}
```

## Design Principles

1. **Auto vs. Curated Separation**:
   - Automated DSP extraction writes `analysis.auto.json`.
   - Curated breakdown cues (`commentary`, `lyrics`, `chords`, `audioCues`, `rhythmPatterns`, and refined `staffEvents`) live in `project.json`.
   - Re-running audio feature extraction NEVER silently overwrites `project.json`.
2. **Exact Time & Beat Dual Addressing**:
   - Every timeline item carries `startSec` / `endSec` (seconds, float) so Remotion maps cleanly to exact frames (`Math.round(sec * fps)`).
   - Musical entities (`sections`, `staffEvents`, `drumHits`, `stemActivity`) also store `bar` (1-indexed) and `beat` (1-indexed within bar) for music-theory clarity and slow-motion rescaling.
3. **Flexible Visual Layout Zones (BV1dsqEBBE8Z + BV1M1486MEX1 Fusion)**:
   - `TopCommentary` occupies the top letterbox bar (`0%–22%` Y).
   - Central `~2.35:1` window (`22%–74%` Y) remains transparent/green-screen by default for user footage; `rhythmPatterns`, `chords`, `staffEvents`, `drumHits`, and `stemActivity` appear on demand in non-overlapping safe slots (or full overlay HUD mode).
   - `BottomLyrics` + slim section indicator occupy the bottom letterbox bar (`74%–100%` Y).
