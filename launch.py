import subprocess
import sys

packages = [
    "gradio",
    "imageio",
    "imageio-ffmpeg",
    "opencv-python",
    "ultralytics",
    "twilio",
    "numpy",
]

print("=" * 55)
print("  Installing all required packages...")
print("=" * 55)

for pkg in packages:
    print(f"\n  Installing {pkg}...", end=" ", flush=True)
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", pkg, "--quiet"],
        capture_output=True, text=True
    )
    if result.returncode == 0:
        print("✓ Done")
    else:
        print(f"✗ Error: {result.stderr.strip()}")

print("\n" + "=" * 55)
print("  All done! Launching app at http://127.0.0.1:7860")
print("=" * 55 + "\n")

# Now run the actual app
import app
