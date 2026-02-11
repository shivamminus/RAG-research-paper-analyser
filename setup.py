"""
Setup and run script for RAG Research Paper Analyzer.

This script helps with:
1. Creating virtual environment
2. Installing dependencies
3. Checking Ollama installation
4. Starting the application
"""
import subprocess
import sys
import os
from pathlib import Path


def run_command(cmd, shell=True):
    """Run a command and return success status."""
    try:
        result = subprocess.run(cmd, shell=shell, check=True, capture_output=True, text=True)
        return True, result.stdout
    except subprocess.CalledProcessError as e:
        return False, e.stderr


def check_python():
    """Check Python version."""
    version = sys.version_info
    print(f"✓ Python {version.major}.{version.minor}.{version.micro}")
    if version.major < 3 or (version.major == 3 and version.minor < 9):
        print("  ⚠️ Python 3.9+ recommended")
    return True


def check_ollama():
    """Check if Ollama is installed and running."""
    print("\nChecking Ollama installation...")
    
    # Check if ollama command exists
    success, output = run_command("ollama --version")
    if not success:
        print("  ❌ Ollama not found. Please install from https://ollama.ai/")
        return False
    
    print(f"  ✓ Ollama installed")
    
    # Check if server is running
    try:
        import requests
        response = requests.get("http://localhost:11434/api/tags", timeout=2)
        if response.status_code == 200:
            print("  ✓ Ollama server is running")
            models = response.json().get("models", [])
            if models:
                print(f"  ✓ Available models: {', '.join(m['name'] for m in models[:3])}")
            else:
                print("  ⚠️ No models found. Run: ollama pull llama3.2")
            return True
    except:
        pass
    
    print("  ⚠️ Ollama server not running. Please run: ollama serve")
    return False


def setup_environment():
    """Set up virtual environment and install dependencies."""
    print("\nSetting up environment...")
    
    venv_path = Path("venv")
    
    if not venv_path.exists():
        print("  Creating virtual environment...")
        success, _ = run_command(f"{sys.executable} -m venv venv")
        if not success:
            print("  ❌ Failed to create virtual environment")
            return False
        print("  ✓ Virtual environment created")
    else:
        print("  ✓ Virtual environment exists")
    
    # Determine pip path based on OS
    if os.name == 'nt':  # Windows
        pip_path = venv_path / "Scripts" / "pip.exe"
    else:
        pip_path = venv_path / "bin" / "pip"
    
    print("  Installing dependencies (this may take a few minutes)...")
    success, output = run_command(f'"{pip_path}" install -r requirements.txt')
    
    if success:
        print("  ✓ Dependencies installed")
        return True
    else:
        print("  ❌ Failed to install dependencies")
        print(output)
        return False


def run_app():
    """Run the Streamlit application."""
    print("\nStarting application...")
    
    # Determine streamlit path
    if os.name == 'nt':  # Windows
        streamlit_path = Path("venv") / "Scripts" / "streamlit.exe"
    else:
        streamlit_path = Path("venv") / "bin" / "streamlit"
    
    if not streamlit_path.exists():
        print("  ❌ Streamlit not found. Please run setup first.")
        return
    
    print(f"  Running: {streamlit_path} run app.py")
    print("\n" + "="*50)
    print("  Open http://localhost:8501 in your browser")
    print("  Press Ctrl+C to stop the server")
    print("="*50 + "\n")
    
    subprocess.run([str(streamlit_path), "run", "app.py"])


def main():
    print("="*50)
    print("  RAG Research Paper Analyzer - Setup")
    print("="*50)
    
    # Check Python
    check_python()
    
    # Parse arguments
    if len(sys.argv) > 1:
        command = sys.argv[1].lower()
        
        if command == "setup":
            setup_environment()
        elif command == "check":
            check_ollama()
        elif command == "run":
            run_app()
        else:
            print(f"Unknown command: {command}")
            print("Usage: python setup.py [setup|check|run]")
    else:
        # Full setup and run
        print("\nRunning full setup...")
        
        if setup_environment():
            check_ollama()
            
            print("\n" + "="*50)
            print("  Setup complete!")
            print("="*50)
            print("\nTo start the application:")
            print("  1. Activate venv: .\\venv\\Scripts\\activate (Windows) or source venv/bin/activate (Linux/Mac)")
            print("  2. Run: streamlit run app.py")
            print("\nOr simply run: python setup.py run")


if __name__ == "__main__":
    main()
