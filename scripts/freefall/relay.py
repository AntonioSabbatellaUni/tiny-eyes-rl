"""127.0.0.1:8000 -> the recorder's unix socket (the Freefall container has no network)."""

import socket
import socketserver
import threading


class H(socketserver.BaseRequestHandler):
    def handle(self):
        u = socket.socket(socket.AF_UNIX)
        u.connect("/shared/model.sock")

        def pump(a, b):
            try:
                while d := a.recv(65536):
                    b.sendall(d)
            except OSError:
                pass
            for s in (a, b):
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

        t = threading.Thread(target=pump, args=(self.request, u), daemon=True)
        t.start()
        pump(u, self.request)
        t.join(5)
        u.close()


class S(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


S(("127.0.0.1", 8000), H).serve_forever()
