"""Entry point: python run.py"""
import subprocess, sys, os

app = os.path.join(os.path.dirname(__file__), 'app.py')
subprocess.run([sys.executable, '-m', 'streamlit', 'run', app, '--server.headless', 'true'])
