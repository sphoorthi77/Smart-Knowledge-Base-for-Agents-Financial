"""Starts an ngrok tunnel pointing to http://localhost:8000 and displays the public URLs."""
import os, sys
from pyngrok import conf, ngrok

# Load token from arg, env, or .env file
token = sys.argv[1] if len(sys.argv) > 1 else os.getenv("NGROK_AUTHTOKEN", os.getenv("NGROK_TOKEN", ""))
if not token:
    env_file = os.path.join(os.path.dirname(__file__), ".env")
    if os.path.exists(env_file):
        with open(env_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("NGROK_AUTHTOKEN=") or line.startswith("NGROK_TOKEN="):
                    token = line.split("=", 1)[1].strip()
                    break

if token:
    ngrok.set_auth_token(token)
    print(f"Configured ngrok authtoken.")

try:
    print("Starting ngrok tunnel to http://localhost:8000 ...")
    tunnel = ngrok.connect(8000)
    public_url = tunnel.public_url.replace("http://", "https://")
    print("\n" + "=" * 65)
    print("🚀 NGROK TUNNEL IS LIVE!")
    print(f"Public Base URL : {public_url}")
    print(f"POST /query     : {public_url}/query")
    print(f"POST /index     : {public_url}/index")
    print(f"Interactive UI  : {public_url}/")
    print(f"Swagger Docs    : {public_url}/docs")
    print("=" * 65)
    print("\nAnyone on any other PC can now query your server at the above URLs!")
    print("Keep this terminal window open. Press Ctrl+C to stop.\n")
    
    ngrok_process = ngrok.get_ngrok_process()
    ngrok_process.proc.wait()
except Exception as e:
    print("\n" + "!" * 65)
    print(f"Error starting ngrok tunnel: {e}\n")
    print("Ngrok requires a free account authtoken to start a session.")
    print("1. Get your free token at: https://dashboard.ngrok.com/get-started/your-authtoken")
    print("2. Run either:")
    print("   python tunnel_ngrok.py <YOUR_AUTHTOKEN>")
    print("   OR")
    print("   .\\ngrok.exe config add-authtoken <YOUR_AUTHTOKEN>")
    print("   .\\ngrok.exe http 8000")
    print("!" * 65)

