@echo off
cd /d "%~dp0..\notebooks"
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 experiment.ipynb > ..\runs\_notebook_exec.log 2>&1
echo %ERRORLEVEL% > ..\runs\_notebook_exec.done
