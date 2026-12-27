/**
 * One-command Premiere Pro & Jianying render preset runner.
 *
 * Presets:
 *   - prores-alpha : ProRes 4444 .mov with true Alpha channel (Premiere Pro V2 direct overlay)
 *   - webm-alpha   : VP9 .webm with Alpha channel (lightweight transparent overlay)
 *   - greenscreen  : H.264 .mp4 with #00FF00 chroma key background (Premiere Ultra Key / Jianying)
 *   - preview      : H.264 .mp4 dark cinema review build with dynamic stem Solo/Mute audio
 *
 * Example (from repo root):
 *   npm --prefix renderer run render:preset -- --project songs/_smoke_demo/project.json --preset prores-alpha --out songs/_smoke_demo/exports/v1/overlay_alpha.mov
 */

import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { spawnSync } from "node:child_process";

function parseArgs(argv) {
  const args = {
    project: null,
    preset: "preview",
    out: null,
    letterbox: null,
    audio: null,
    frames: null,
    concurrency: "4",
    log: null,
    showLyrics: true,
  };
  for (let i = 0; i < argv.length; i++) {
    const raw = argv[i];
    const eqIdx = raw.indexOf("=");
    const k = eqIdx >= 0 ? raw.slice(0, eqIdx) : raw;
    const nextVal = () => (eqIdx >= 0 ? raw.slice(eqIdx + 1) : argv[++i]);

    if (k === "--project") args.project = nextVal();
    else if (k === "--preset") args.preset = nextVal();
    else if (k === "--out") args.out = nextVal();
    else if (k === "--letterbox") args.letterbox = nextVal();
    else if (k === "--audio") args.audio = nextVal() === "true";
    else if (k === "--frames") args.frames = nextVal();
    else if (k === "--concurrency") args.concurrency = nextVal();
    else if (k === "--log") args.log = nextVal();
    else if (k === "--no-lyrics") args.showLyrics = false;
  }
  return args;
}

const args = parseArgs(process.argv.slice(2));
const callerCwd = process.env.INIT_CWD || process.cwd();
const rendererDir = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1")), "..");

let projectJson = null;
let publicDir = null;
if (args.project) {
  const projPath = path.resolve(callerCwd, args.project);
  if (!fs.existsSync(projPath)) {
    console.error(`[render-presets] Project JSON not found: ${projPath}`);
    process.exit(1);
  }
  projectJson = JSON.parse(fs.readFileSync(projPath, "utf8"));
  const stemsDir = path.join(path.dirname(projPath), "stems");
  publicDir = fs.existsSync(stemsDir) ? stemsDir : null;
}

const PRESETS = {
  "prores-alpha": {
    compositionId: "MusicBreakdown-Alpha",
    ext: ".mov",
    renderMode: "alpha",
    defaultLetterbox: "solid-bars",
    defaultAudio: false,
    remotionFlags: [
      "--codec=prores",
      "--prores-profile=4444",
      "--pixel-format=yuva444p10le",
      "--image-format=png",
    ],
  },
  "webm-alpha": {
    compositionId: "MusicBreakdown-Alpha",
    ext: ".webm",
    renderMode: "alpha",
    defaultLetterbox: "solid-bars",
    defaultAudio: false,
    remotionFlags: [
      "--codec=vp9",
      "--pixel-format=yuva420p",
      "--image-format=png",
    ],
  },
  greenscreen: {
    compositionId: "MusicBreakdown-GreenScreen",
    ext: ".mp4",
    renderMode: "greenscreen",
    defaultLetterbox: "transparent-bars",
    defaultAudio: false,
    remotionFlags: ["--codec=h264", "--pixel-format=yuv420p", "--crf=16"],
  },
  preview: {
    compositionId: "MusicBreakdown-Preview",
    ext: ".mp4",
    renderMode: "preview",
    defaultLetterbox: "solid-bars",
    defaultAudio: true,
    remotionFlags: ["--codec=h264", "--pixel-format=yuv420p", "--crf=18"],
  },
};

const spec = PRESETS[args.preset];
if (!spec) {
  console.error(`[render-presets] Unknown preset '${args.preset}'. Choose: ${Object.keys(PRESETS).join(", ")}`);
  process.exit(1);
}

const slug = projectJson?.meta?.slug ?? "demo";
const defaultOut = path.resolve(rendererDir, "out", `${slug}_${args.preset}${spec.ext}`);
const outPath = args.out ? path.resolve(callerCwd, args.out) : defaultOut;
if (fs.existsSync(outPath)) {
  console.error(`[render-presets] Output already exists: ${outPath}. Choose a new version directory with --out.`);
  process.exit(1);
}
fs.mkdirSync(path.dirname(outPath), { recursive: true });

const propsPayload = {
  ...(projectJson ? { project: projectJson } : {}),
  renderMode: spec.renderMode,
  letterboxMode: args.letterbox ?? spec.defaultLetterbox,
  enableAudio: args.audio !== null ? args.audio : spec.defaultAudio,
  showLyrics: args.showLyrics,
};

const tmpPropsPath = path.join(os.tmpdir(), `remotion_props_${Date.now()}.json`);
fs.writeFileSync(tmpPropsPath, JSON.stringify(propsPayload), "utf8");

const remotionBin = path.join(
  rendererDir,
  "node_modules",
  ".bin",
  process.platform === "win32" ? "remotion.cmd" : "remotion",
);

const cliArgs = [
  "render",
  "src/index.ts",
  spec.compositionId,
  outPath,
  `--props=${tmpPropsPath}`,
  `--concurrency=${args.concurrency}`,
  ...spec.remotionFlags,
];

if (publicDir && propsPayload.enableAudio) {
  cliArgs.push(`--public-dir=${publicDir}`);
}
if (args.frames) {
  cliArgs.push(`--frames=${args.frames}`);
}
if (args.log) {
  cliArgs.push(`--log=${args.log}`);
}

console.log(`[render-presets] Preset=${args.preset} -> ${outPath}`);
const res = spawnSync(remotionBin, cliArgs, {
  cwd: rendererDir,
  stdio: "inherit",
  shell: process.platform === "win32",
});

try {
  fs.unlinkSync(tmpPropsPath);
} catch {
  // ignore cleanup error
}

process.exit(res.status ?? 1);
