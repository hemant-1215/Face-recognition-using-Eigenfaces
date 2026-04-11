#!/usr/bin/env python3
"""
Minimal TCP server for debugging
"""

import socket
import threading
import ssl
import os
import sys
sys.path.append('/home/hemant/Desktop/project')
import database

HOST = '0.0.0.0'
PORT = 9999
CERT_FILE = "cert.pem"
KEY_FILE = "key.pem"

# Simple server without SSL first
def start_plain_server():
    print("=== STARTING PLAIN TCP SERVER ===")
    print(f"Host: {HOST}:{PORT}")
    
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind((HOST, PORT))
        server.listen(5)
        print("Plain TCP server listening...")
        
        while True:
            try:
                client, addr = server.accept()
                print(f"[+] Connected: {addr}")
                
                # Handle plain connection
                try:
                    data = client.recv(1024).decode().strip()
                    print(f"[<-] {addr}: {data}")
                    
                    if data == "VIEW":
                        # Simple response
                        response = "AVAILABLE:A1,A2,A3,A4,A5"
                        client.send(response.encode())
                        print(f"[->] {addr}: {response}")
                    elif data == "QUIT":
                        break
                    else:
                        client.send(b"ERROR: Unknown command")
                        
                except Exception as e:
                    print(f"[!] Error: {e}")
                finally:
                    client.close()
                    print(f"[-] Disconnected: {addr}")
                    
            except Exception as e:
                print(f"[!] Accept error: {e}")

def start_ssl_server():
    print("=== STARTING SSL TCP SERVER ===")
    print(f"Host: {HOST}:{PORT}")
    
    # Check certificates
    if not os.path.exists(CERT_FILE) or not os.path.exists(KEY_FILE):
        print("Generating certificates...")
        os.system(f'openssl req -x509 -newkey rsa:2048 -nodes -keyout {KEY_FILE} -out {CERT_FILE} -days 365 -subj "/CN=localhost" 2>/dev/null')
    
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(CERT_FILE, KEY_FILE)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind((HOST, PORT))
        server.listen(5)
        print("SSL TCP server listening...")
        
        while True:
            try:
                client, addr = server.accept()
                print(f"[+] Connected: {addr}")
                
                # Wrap with SSL
                try:
                    ssl_socket = context.wrap_socket(client, server_hostname=None)
                    print(f"[+] SSL established: {addr}")
                    
                    data = ssl_socket.recv(1024).decode().strip()
                    print(f"[<-] {addr}: {data}")
                    
                    if data == "VIEW":
                        response = "AVAILABLE:A1,A2,A3,A4,A5"
                        ssl_socket.send(response.encode())
                        print(f"[->] {addr}: {response}")
                    elif data == "QUIT":
                        break
                    else:
                        ssl_socket.send(b"ERROR: Unknown command")
                        
                except Exception as e:
                    print(f"[!] SSL Error: {e}")
                finally:
                    try:
                        ssl_socket.close()
                    except:
                        pass
                    print(f"[-] Disconnected: {addr}")
                    
            except Exception as e:
                print(f"[!] Accept error: {e}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "ssl":
        start_ssl_server()
    else:
        start_plain_server()
