"""Read-only loopback service. The target is fixed at startup."""
import json
import threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from .scanner import Scanner,ScanOptions
from .render import dashboard


def make_server(root,port,mode):
    scanner=Scanner(ScanOptions(mode=mode))
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            hosts={f"{x}:{self.server.server_port}" for x in ("localhost","127.0.0.1")}
            if self.headers.get("Host") not in hosts or self.headers.get("Sec-Fetch-Site")=="cross-site":
                return self.send_error(403)
            bundle=self.server.bundle
            if self.path not in bundle:
                return self.send_error(404)
            mime,data=bundle[self.path]
            self.send_response(200)
            self.send_header("Content-Type",mime+"; charset=utf-8")
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Content-Length",str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    def refresh():
        report=scanner.scan(root)
        history.append(dict(utc=report.created_utc,decision=report.decision,
                       digest=report.metadata.get("artifact_digest"),findings=len(report.findings)))
        del history[:-100]
        server.bundle={"/":("text/html",dashboard(report).encode()),
                       "/v1/report":("application/json",json.dumps(report.to_dict(),allow_nan=False).encode()),
                       "/v1/history":("application/json",json.dumps(history).encode())}
    history=[]
    server=ThreadingHTTPServer(("127.0.0.1",port),Handler)
    server.refresh=refresh
    refresh()
    return server


def serve(root,port,interval,mode):
    if interval<10:
        raise ValueError("Minimum refresh interval is 10 seconds")
    server=make_server(root,port,mode)
    stop=threading.Event()
    def loop():
        while not stop.wait(interval):
            try:
                server.refresh()
            except Exception:
                server.bundle={"/":("text/plain",b"Refresh failed. Previous report withdrawn.")}
    threading.Thread(target=loop,daemon=True).start()
    print(f"Dashboard at http://127.0.0.1:{server.server_port}/",flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.server_close()
