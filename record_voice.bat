@echo off
REM Phase 15: record your voice for Jarvis (stays on this PC in data\voice\mine).
REM   record_voice.bat            the wake word (say "Jarvis" 40 times, ~3 min), then 80 commands (~8 min)
REM   record_voice.bat check      how loud your microphone hears you
call .venv\Scripts\activate
if "%1"=="check" (
  python -m jarvis.voice.record check
  exit /b
)
echo.
echo  Part 1 of 2: the wake word. Say "Jarvis" each time you see the prompt.
echo.
python -m jarvis.voice.record wake 40
echo.
echo  Part 2 of 2: read short commands aloud, as you'd say them to Jarvis.
echo.
python -m jarvis.voice.record commands 80
echo.
echo Done. Next: train_voice.bat (downloads ~9 GB once, then trains overnight).
