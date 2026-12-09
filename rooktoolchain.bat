@echo off
rem RookToolchain launcher: download -> extract -> train -> SPRT in one command.
rem Usage: rooktoolchain.bat pipeline 2018-05
cd /d "%~dp0"
python tools\rooktoolchain.py %*
