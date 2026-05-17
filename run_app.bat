@echo off
echo =====================================================
echo  AI Campus Safety System - Auto Setup and Launch
echo =====================================================
echo.

echo [1/5] Installing gradio...
pip install gradio --quiet
echo Done.

echo [2/5] Installing imageio and imageio-ffmpeg...
pip install imageio imageio-ffmpeg --quiet
echo Done.

echo [3/5] Installing opencv-python...
pip install opencv-python --quiet
echo Done.

echo [4/5] Installing ultralytics (YOLOv8)...
pip install ultralytics --quiet
echo Done.

echo [5/5] Installing twilio and numpy...
pip install twilio numpy --quiet
echo Done.

echo.
echo =====================================================
echo  All packages installed! Launching app...
echo  Open browser at: http://127.0.0.1:7860
echo =====================================================
echo.

python app.py

pause
