@echo off
REM Phase 15: Jarvis's ears. Downloads the speech data once (~9 GB: LibriSpeech clean-100 + dev, Speech Commands),
REM trains the wake word (~25 min, needs record_voice.bat first), then speech recognition (overnight; resumes if
REM stopped - just run this again). Watch: Get-Content checkpoints\voice_log.txt -Wait -Tail 5
REM   train_voice.bat --only wake      just the wake word
REM   train_voice.bat --hours 8        stop recognition after 8 hours (run again later to continue)
call .venv\Scripts\activate
python -c "import soundfile" 2>nul || pip install soundfile
echo Training Jarvis's ears. Progress: checkpoints\voice_log.txt
python -u -m training.voice.run %* >> checkpoints\voice_log.txt 2>&1
set CODE=%ERRORLEVEL%
findstr /C:"wake word:" /C:"speech recognition:" /C:"READY" /C:"Below the bar" /C:"Traceback" /C:"Skipping" checkpoints\voice_log.txt
if %CODE%==0 (echo Done. Restart Jarvis, then say "Jarvis" or press Ctrl+Alt+V.) else if %CODE%==5 (echo Trained, but not past the bar yet: run train_voice.bat again to keep training.) else (echo See checkpoints\voice_log.txt)
exit /b %CODE%
