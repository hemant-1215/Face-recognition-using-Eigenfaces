#!/bin/bash

echo "=== Certificate Setup for Seat Reservation System ==="
echo ""

# Server IP
SERVER_IP="192.168.1.203"

echo "1. Generating TCP Server SSL Certificate..."
openssl req -x509 -newkey rsa:2048 -nodes -keyout key.pem -out cert.pem -days 365 \
    -subj "/CN=${SERVER_IP}" \
    -addext "subjectAltName=IP:${SERVER_IP},IP:127.0.0.1" 2>/dev/null

echo "2. Generating Flask API SSL Certificate..."
openssl req -x509 -newkey rsa:2048 -nodes -keyout flask_key.pem -out flask_cert.pem -days 365 \
    -subj "/CN=${SERVER_IP}" \
    -addext "subjectAltName=IP:${SERVER_IP},IP:127.0.0.1" 2>/dev/null

echo ""
echo "=== Certificate Information ==="
echo "TCP Server Certificate: cert.pem, key.pem"
echo "Flask API Certificate: flask_cert.pem, flask_key.pem"
echo ""
echo "=== Browser Setup Instructions ==="
echo "For Chrome/Firefox/Safari:"
echo "1. Open https://192.168.1.203:5000/api/health in browser"
echo "2. Accept the security warning (click 'Advanced' -> 'Proceed anyway')"
echo "3. The certificate will be trusted for this session"
echo ""
echo "For permanent trust (optional):"
echo "1. Import cert.pem into your browser's certificate authorities"
echo "2. Mark it as 'Trusted' for SSL connections"
echo ""
echo "=== URLs ==="
echo "Frontend: https://localhost:5173/"
echo "API: https://192.168.1.203:5000/api/"
echo "TCP Server: 192.168.1.203:9999 (SSL)"
echo ""
echo "Certificates generated successfully!  "
