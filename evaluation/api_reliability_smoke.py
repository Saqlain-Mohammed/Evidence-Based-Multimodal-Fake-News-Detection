"""Start the project on loopback and send actual multipart HTTP requests."""
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET

import requests
import uvicorn

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"backend"),str(ROOT)]


def main():
    sample=ROOT/"tests/samples"
    rows=[]
    with tempfile.TemporaryDirectory() as tmp, socket.socket() as sock:
        os.environ["VERITAS_REPORTS_FILE"]=str(Path(tmp)/"reports.db")
        os.environ["VERITAS_WARM_MODELS"]="0"
        from app import app
        sock.bind(("127.0.0.1",0))
        server=uvicorn.Server(uvicorn.Config(app,log_level="error",access_log=False))
        thread=threading.Thread(target=server.run,kwargs=dict(sockets=[sock]),daemon=True)
        thread.start()
        base=f"http://127.0.0.1:{sock.getsockname()[1]}"
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(.05)
            response=requests.get(base+"/api/health",timeout=15)
            response.raise_for_status()
            for mode,filename in (("text","text.txt"),("image","image.png"),("video","video.avi"),("audio","audio.wav")):
                raw=(sample/filename).read_bytes()
                start=time.monotonic()
                response=requests.post(base+"/api/v2/analyze",data=dict(mode=mode,save="false"),
                                       files={"file":(filename,raw)},timeout=120)
                response.raise_for_status()
                report=response.json()
                active=[s["id"] for s in report["signals"] if s["status"]=="analyzed"]
                assert report["request_id"] and active and not report["saved"] and report["verdict"]==report["findings"]["classification"]
                rows.append(dict(mode=mode,seconds=round(time.monotonic()-start,2),signals=active,
                                 verdict=report["verdict"],provenance=report.get("provenance",{}).get("status")))
            # Discover a current publisher article, then submit its actual headline.
            feed=requests.get("https://www.factcheck.org/feed/",timeout=20)
            feed.raise_for_status()
            title=ET.fromstring(feed.content).findtext("./channel/item/title")
            start=time.monotonic()
            result=requests.post(base+"/api/v2/analyze",data=dict(mode="news",text=title,live_evidence="true",save="false"),timeout=180)
            result.raise_for_status()
            report=result.json()
            assert report["evidence"]["claims"]
            pages=[r for r in report["evidence"]["items"] if r.get("link_status")=="retrieved"]
            rows.append(dict(mode="news",query=title,verdict=report["verdict"],seconds=round(time.monotonic()-start,2),
                             provider_status=report["evidence"]["providers"],retrieved_pages=[r["url"] for r in pages],
                             quoted_sources=[r["url"] for r in pages if r.get("comparison")]))
            if not pages:
                raise RuntimeError("Live providers returned no retrievable page in this run")
        finally:
            server.should_exit=True
            thread.join(timeout=15)
    (ROOT/"evaluation/api_reliability_smoke.json").write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    main()
