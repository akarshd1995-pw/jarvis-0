@echo off
REM Phase 36: the document reader. Fine-tunes your pretrained Jarvis-LM base to answer questions from your files.
REM Needs train_lm.bat to have finished pretraining (checkpoints\lm_pretrain.pt). About 30-60 minutes on the RTX 5070.
REM Watch progress in another window:  Get-Content checkpoints\reader_log.txt -Wait -Tail 5
call .venv\Scripts\activate
if not exist checkpoints\lm_pretrain.pt (
  echo Pretrain Jarvis-LM first: train_lm.bat
  exit /b 2
)
echo Training the document reader. Progress: checkpoints\reader_log.txt
python -u -m training.reader.train %* > checkpoints\reader_log.txt 2>&1
set CODE=%ERRORLEVEL%
findstr /C:"exact " /C:"READY" /C:"Below the bar" /C:"Traceback" checkpoints\reader_log.txt
if %CODE%==0 (echo Done. Restart Jarvis and ask it about your documents.) else if %CODE%==5 (echo Trained, but below the bar: Jarvis quotes the best passage instead of answering.) else (echo Something went wrong: see checkpoints\reader_log.txt)
exit /b %CODE%
