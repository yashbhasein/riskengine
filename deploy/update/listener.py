"""Receives the "look for updates" signal and leaves a file that systemd watches.

The request is never read: whoever sends it can only make the server look at GitHub, at most every 15 seconds.
"""
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

asked = threading.Event()


class Handler(BaseHTTPRequestHandler):
    timeout = 10

    def do_POST(self):
        asked.set()
        body = b"looking for updates\n"
        self.send_response(202)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def log_message(self, *args):
        pass


def relay():
    while True:
        asked.wait()
        asked.clear()
        open("/signal/requested", "w").close()
        time.sleep(15)


threading.Thread(target=relay, daemon=True).start()
ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
