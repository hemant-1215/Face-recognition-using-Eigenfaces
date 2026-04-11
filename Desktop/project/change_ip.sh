#!/bin/bash

echo "=== IP Updater & Certificate Generator ==="

if [ -z "$1" ]; then
    read -p "Enter the NEW server IP address: " NEW_IP
else
    NEW_IP=$1
fi

if [ -z "$NEW_IP" ]; then
    echo "Error: IP address cannot be empty."
    exit 1
fi

echo ""
echo "[1] Generating new TCP Server SSL Certificate for $NEW_IP..."
openssl req -x509 -newkey rsa:2048 -nodes -keyout key.pem -out cert.pem -days 365 \
    -subj "/CN=${NEW_IP}" \
    -addext "subjectAltName=IP:${NEW_IP},IP:127.0.0.1" 2>/dev/null

echo "[2] Generating new Flask API SSL Certificate for $NEW_IP..."
openssl req -x509 -newkey rsa:2048 -nodes -keyout flask_key.pem -out flask_cert.pem -days 365 \
    -subj "/CN=${NEW_IP}" \
    -addext "subjectAltName=IP:${NEW_IP},IP:127.0.0.1" 2>/dev/null

echo ""
echo "=== IMPORTANT: Code Updates Required ==="
echo "You must manually update the following files to use the new IP ($NEW_IP):"
echo ""
echo "  1. app.py (The Flask API Gateway)"
echo "     - Update 'TCP_HOST = \"...\"' (search for TCP_HOST)"
echo "     - Update the URL strings inside the CORS(...) setup block."
echo ""
echo "  2. frontend/src/App.jsx (The React App)"
echo "     - Update 'return \"http://...:5000/api\";' inside the getApiUrl() function at the top of the file."
echo ""
echo "  3. server.py (On your separate server machine)"
echo "     - Update 'server_ip = \"...\"' inside the generate_cert() function."
echo ""
echo "=== Next Steps ==="
echo "1. Securely copy the new 'cert.pem' and 'key.pem' to your external server."
echo "2. Restart server.py"
echo "3. Restart app.py"
echo "4. (Optional) Restart Vite (npm run dev)"
echo ""
echo "Done! Certificates generated successfully."
