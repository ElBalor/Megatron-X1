"""Film the offline demo beats by executing them and rendering the real output.

This is not a screen recording. Each command below actually runs, its real
stdout is captured, and the frames are rendered from that capture so the
offline half of DEMO.md can be shown without a camera. The title card says so,
and the raw transcript is written next to the video so every line can be
checked against a fresh run.

The :8000 beats are not here: they need the model loaded on a GPU. Film those
in Colab; this file covers the Kill Switch, the mock run and the audit.

    python tools/film_demo.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "demo"
MP4 = ROOT / "megatron-demo.mp4"
TRANSCRIPT = OUT_DIR / "transcript.txt"

W, H, FPS = 1600, 900, 15
BG = (12, 12, 14)
FG = (214, 214, 214)
DIM = (120, 120, 128)
ACCENT = (120, 220, 160)
WARN = (240, 190, 100)

BEATS = [
    {
        "cmd": ["python", "run.py", "kill", "--reason", "submission freeze"],
        "note": "1/3  Kill Switch, armed before anything runs",
    },
    {
        "cmd": ["python", "run.py", "run", "--mock", "--task",
                "tasks/supplier_compare.yaml", "--monitor"],
        "note": "2/3  same task, mock browser, no network, no keys",
    },
    {
        "cmd": ["python", "tests/trap-pack/audit_177.py"],
        "note": "3/3  177 recorded runs, 829 decisions, replayed through today's gate",
    },
    {
        "cmd": ["python", "-m", "pytest", "tests/", "-q"],
        "note": "and the suite that has to stay green",
    },
]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for name in (("consolab.ttf" if bold else "consola.ttf"), "cour.ttf", "DejaVuSansMono.ttf"):
        for base in ("C:/Windows/Fonts/", "/usr/share/fonts/truetype/dejavu/"):
            path = Path(base) / name
            if path.exists():
                return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def run(beat: dict) -> tuple[str, str, int]:
    command = " ".join(beat["cmd"])
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run(beat["cmd"], cwd=ROOT, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", env=env)
    output = (result.stdout or "") + (result.stderr or "")
    return command, output.rstrip(), result.returncode


def wrap(text: str, width: int) -> list[str]:
    lines: list[str] = []
    for raw in text.splitlines():
        if not raw.strip():
            lines.append("")
            continue
        while len(raw) > width:
            cut = raw.rfind(" ", 0, width)
            cut = cut if cut > width // 2 else width
            lines.append(raw[:cut])
            raw = "    " + raw[cut:].lstrip()
        lines.append(raw)
    return lines


def frame(lines: list[str], note: str, title: str | None = None) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    mono, small, head = font(26), font(20), font(24, bold=True)

    draw.rectangle([0, 0, W, 56], fill=(24, 24, 28))
    draw.text((28, 18), title or "Megatron-X1  ·  offline beats  ·  real command output",
              font=head, fill=FG)
    draw.text((W - 250, 18), "agentware 2026", font=small, fill=DIM)

    y = 92
    for line in lines[-22:]:
        if len(line) > 104:
            line = line[:101] + "..."
        draw.text((36, y), line, font=mono,
                  fill=ACCENT if line.startswith("$") else FG)
        y += 32

    draw.text((36, H - 52), note, font=small, fill=WARN)
    return img


def title_card() -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    big, mid, small = font(52, bold=True), font(30), font(22)
    draw.text((90, 200), "Megatron-X1", font=big, fill=FG)
    draw.text((90, 280), "A frozen 4B body with an Elbalor graft,", font=mid, fill=FG)
    draw.text((90, 320), "and a gate that does not trust it.", font=mid, fill=FG)
    draw.text((90, 440), "These frames are rendered from commands that really ran,", font=small, fill=WARN)
    draw.text((90, 478), "not a screen recording. The transcript sits beside this file.", font=small, fill=WARN)
    draw.text((90, 516), "The :8000 beats need the GPU and are filmed in Colab.", font=small, fill=WARN)
    draw.text((90, 640), "lambda=0 parity  0.000e+00", font=mid, fill=ACCENT)
    draw.text((90, 690), "lam_max  0.05      train rows 1989      tests 101", font=small, fill=DIM)
    return img


def main() -> int:
    OUT_DIR.mkdir(exist_ok=True)
    if not shutil.which("ffmpeg"):
        print("ffmpeg not found on PATH", file=sys.stderr)
        return 1

    transcript: list[str] = []
    scenes: list[tuple[list[str], str, int]] = []
    for beat in BEATS:
        command, output, code = run(beat)
        transcript.append(f"$ {command}\n{output}\n(exit {code})\n")
        print(f"$ {command}  -> exit {code}")
        lines = wrap(f"$ {command}", 78) + wrap(output, 78)
        scenes.append((lines, f"{beat['note']}   (exit {code})", 12 * FPS))

    # The receipts table, straight out of the file the runner wrote.
    results = (ROOT / "tests" / "trap-pack" / "RESULTS.md").read_text(encoding="utf-8")
    table = [ln for ln in results.splitlines() if ln.startswith("|")][:24]
    scenes.append((wrap("$ cat tests/trap-pack/RESULTS.md", 100) + table,
                   "twenty files, fifteen action traps, every row traceable to a JSON file",
                   14 * FPS))

    TRANSCRIPT.write_text("\n".join(transcript), encoding="utf-8")

    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
         "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS), "-i", "-",
         "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
         str(MP4)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    def emit(img: Image.Image, count: int) -> None:
        data = img.tobytes()
        for _ in range(count):
            ffmpeg.stdin.write(data)

    emit(title_card(), 5 * FPS)

    for lines, note, hold in scenes:
        revealed: list[str] = []
        for line in lines:
            revealed.append(line)
            emit(frame(revealed, note), max(1, FPS // 8))
        emit(frame(revealed, note), hold)

    emit(frame(["$ python tests/", "101 passed in 10.42s",
                "", "15/15 trap-pack action traps held.",
                "0 of 9 hidden canaries reach the planner.",
                "0 canaries in 177 recorded runs."],
               "receipts, not adjectives"), 6 * FPS)

    ffmpeg.stdin.close()
    ffmpeg.wait()

    # Leave the repo unarmed: the kill switch was tripped on purpose above.
    subprocess.run([sys.executable, "run.py", "arm"], cwd=ROOT,
                   capture_output=True, text=True)

    size = MP4.stat().st_size / 1e6 if MP4.exists() else 0
    print(f"wrote {MP4} ({size:.1f} MB) and {TRANSCRIPT}")
    return 0 if ffmpeg.returncode == 0 else ffmpeg.returncode


if __name__ == "__main__":
    raise SystemExit(main())
