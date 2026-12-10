"""Generate SEANCE 2.0 maritime-navy icon and run PyInstaller build into ../../dist."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_ROOT = REPO_ROOT.parent
STATIC_DIR = REPO_ROOT / "seance_fast" / "static"
ICO_PATH = STATIC_DIR / "seance_icon.ico"
ENTRY_PY = REPO_ROOT / "seance_fast" / "desktop.py"


def make_icon(out_ico: Path) -> None:
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    # Direction A Swiss Scientific Instrument: matte obsidian base + Signal Orange top bar
    draw.rounded_rectangle([12, 12, size - 12, size - 12], radius=16, fill="#111418")
    draw.rectangle([12, 12, size - 12, 34], fill="#ea580c")
    try:
        font = ImageFont.truetype("segoeui.ttf", 112)
    except Exception:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), "SF", font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text(
        ((size - tw) / 2, (size - th) / 2 - bbox[1] + 6),
        "SF",
        fill="#ffffff",
        font=font,
    )
    img.save(out_ico, format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (32, 32), (16, 16)])


def main() -> int:
    make_icon(ICO_PATH)
    dist_dir = WORK_ROOT / "dist"
    build_dir = WORK_ROOT / "build"
    spec_dir = WORK_ROOT / "build"

    # PyInstaller entrypoint wrapper so relative imports resolve identically inside frozen exe
    runner = build_dir / "run_desktop_entry.py"
    runner.parent.mkdir(parents=True, exist_ok=True)
    runner.write_text(
        "import multiprocessing\n"
        "from seance_fast.desktop import main\n"
        "if __name__ == '__main__':\n"
        "    multiprocessing.freeze_support()\n"
        "    raise SystemExit(main())\n",
        encoding="utf-8",
    )

    excludes = [
        "torch", "torchvision", "torchaudio", "transformers", "sentence_transformers",
        "scipy", "sklearn", "scikit-learn", "matplotlib", "pytest", "IPython",
        "jupyter", "notebook", "onnxruntime",
    ]
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--noconsole",
        "--name", "SEANCE_Fast",
        "--icon", str(ICO_PATH),
        "--distpath", str(dist_dir),
        "--workpath", str(build_dir),
        "--specpath", str(spec_dir),
        "--paths", str(REPO_ROOT),
        "--add-data", f"{STATIC_DIR};seance_fast/static",
        "--hidden-import", "seance_fast.ui",
        "--hidden-import", "seance_fast.engine",
        "--hidden-import", "seance_fast.lexicons",
        "--hidden-import", "seance_fast.io_utils",
        "--hidden-import", "seance_fast.modern_addons",
        "--hidden-import", "seance_fast.vader_legacy",
    ]
    for ex in excludes:
        cmd.extend(["--exclude-module", ex])
    cmd.append(str(runner))

    subprocess.run(cmd, check=True)
    exe_path = dist_dir / "SEANCE_Fast" / "SEANCE_Fast.exe"
    assert exe_path.is_file(), f"Missing built exe: {exe_path}"
    chk = subprocess.run([str(exe_path), "--check"], capture_output=True, text=True, check=True)
    print("CHECK OUTPUT:", chk.stdout.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
