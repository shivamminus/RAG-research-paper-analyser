@echo off
echo ================================================
echo   RAG Research Paper Analyzer - Quick Start
echo ================================================
echo.

REM Check if venv exists
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
    if errorlevel 1 (
        echo Failed to create virtual environment!
        pause
        exit /b 1
    )
    echo Virtual environment created.
    echo.
)

REM Activate venv
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Check if dependencies are installed
pip show streamlit >nul 2>&1
if errorlevel 1 (
    echo Installing dependencies ^(this may take a few minutes^)...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo Failed to install dependencies!
        pause
        exit /b 1
    )
    echo Dependencies installed.
    echo.
)

REM Check Ollama
echo Checking Ollama...
ollama --version >nul 2>&1
if errorlevel 1 (
    echo.
    echo WARNING: Ollama not found!
    echo Please install Ollama from https://ollama.ai/
    echo The application will start, but chat functionality won't work.
    echo.
) else (
    echo Ollama is installed.
)

echo.
echo ================================================
echo   Starting application...
echo   Open http://localhost:8501 in your browser
echo   Press Ctrl+C to stop
echo ================================================
echo.

streamlit run app.py

pause
