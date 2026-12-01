"""Dual HTTP (8000) and HTTPS (8443) static server for local & Radmin VPN access."""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import ssl
import threading


ROOT_DIR = Path(__file__).resolve().parent.parent
SERVER_DIR = Path(__file__).resolve().parent
CERT_FILE = SERVER_DIR / "cert.pem"
KEY_FILE = SERVER_DIR / "key.pem"

HOST = "0.0.0.0"
HTTP_PORT = 8000
HTTPS_PORT = 8443
RADMIN_IP = "26.75.75.81"


class QuietHandler(SimpleHTTPRequestHandler):
    """Static file handler serving the workspace root without directory caching issues."""

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def main() -> None:
    handler = partial(QuietHandler, directory=str(ROOT_DIR))

    http_server = ThreadingHTTPServer((HOST, HTTP_PORT), handler)
    https_server = None

    print(f"Serving workspace: {ROOT_DIR}", flush=True)
    print(f"  Local HTTP : http://localhost:{HTTP_PORT}", flush=True)
    print(f"  Radmin HTTP: http://{RADMIN_IP}:{HTTP_PORT}", flush=True)

    if CERT_FILE.is_file() and KEY_FILE.is_file():
        https_server = ThreadingHTTPServer((HOST, HTTPS_PORT), handler)
        ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_ctx.load_cert_chain(certfile=str(CERT_FILE), keyfile=str(KEY_FILE))
        https_server.socket = ssl_ctx.wrap_socket(https_server.socket, server_side=True)
        print(f"  Radmin HTTPS (webcam): https://{RADMIN_IP}:{HTTPS_PORT}", flush=True)
        https_thread = threading.Thread(target=https_server.serve_forever, daemon=True)
        https_thread.start()
    else:
        print(
            "  HTTPS disabled (server/cert.pem or server/key.pem not found; "
            "generate with openssl for LAN/VPN webcam access).",
            flush=True,
        )

    try:
        http_server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        http_server.shutdown()
        if https_server is not None:
            https_server.shutdown()


if __name__ == "__main__":
    main()
