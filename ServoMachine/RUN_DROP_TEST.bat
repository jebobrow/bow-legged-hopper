@echo off
cd /d "%~dp0"
call conda activate mujoco_env 2>nul
python -m scripts.drop_test %*
pause
