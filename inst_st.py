
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "sentence-transformers", "--no-warn-script-location"], check=False)
try:
    from sentence_transformers import SentenceTransformer
    print("sentence-transformers OK")
except Exception as e:
    print("FALHOU:", str(e)[:200])
