@echo off
REM Phase 13: the UI element detector. Trains from scratch on fake app screens (no downloads), about 40-60 minutes
REM on the RTX 5070. Watch progress in another window:  Get-Content checkpoints\screen_log.txt -Wait -Tail 5
call .venv\Scripts\activate
echo Training the UI element detector. Progress: checkpoints\screen_log.txt
python -u -m training.screen.train %* > checkpoints\screen_log.txt 2>&1
set CODE=%ERRORLEVEL%
findstr /C:"precision" /C:"READY" /C:"Below the bar" /C:"Traceback" checkpoints\screen_log.txt
if %CODE%==0 (echo Done. Restart Jarvis.) else if %CODE%==5 (echo Trained, but below the bar: Jarvis finds things by their text until it passes.) else (echo Something went wrong: see checkpoints\screen_log.txt)
exit /b %CODE%
