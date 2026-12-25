@echo off
setlocal
cd /d "%~dp0"
title push riskengine to GitHub
where git >nul 2>&1 || (echo Git is not installed. Get it from https://git-scm.com/download/win and run this again. & pause & exit /b 1)
if not exist .git (
  git init -b main
  git remote add origin https://github.com/yashbhasein/riskengine.git
)
git add -A
git commit -m "volengine v0.4: volatility forecasting engine and portfolio risk layer" 2>nul
git fetch origin 2>nul
git rev-parse --verify -q origin/main >nul && git merge origin/main --allow-unrelated-histories -X ours -m "merge existing GitHub content"
git push -u origin main
if errorlevel 1 (echo. & echo PUSH FAILED - see the message above.) else (echo. & echo DONE: https://github.com/yashbhasein/riskengine)
pause
