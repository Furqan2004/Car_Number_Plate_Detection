from pyngrok import ngrok

# Replace 'YOUR_AUTHTOKEN' with the one from your ngrok dashboard
# !ngrok config add-authtoken 2vffmIzyZj3wxPHBrlcxoRa5cIW_3NPBk32T66kcpkqKomBWR

# Open a tunnel to port 8000
public_url = ngrok.connect(5173)
print("Public URL:", public_url)