"""Exercise concurrent loopback requests, real local tokens and recovery."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time

import requests
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"backend"),str(ROOT)]
from accounts import provision


def main():
    with tempfile.TemporaryDirectory() as tmp, socket.socket() as listener:
        temp = Path(tmp)
        reports = temp/"reports.db"
        accounts = temp/"accounts.db"
        os.environ["VERITAS_ACCOUNTS_FILE"] = str(accounts)
        os.environ["VERITAS_REPORTS_FILE"] = str(reports)
        os.environ["VERITAS_WARM_MODELS"] = "0"
        from app import app
        headers = [{"Authorization":"Bearer "+provision(accounts,name)} for name in ("first","second")]
        listener.bind(("127.0.0.1",0))
        address = f"http://127.0.0.1:{listener.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app,log_level="error",access_log=False))
        runner = threading.Thread(target=server.run,kwargs={"sockets":[listener]},daemon=True)
        runner.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(.05)
            path = address+"/api/v2/analyze"
            sample = (ROOT/"tests/samples/text.txt").read_bytes()
            denied = requests.post(path,data={"mode":"text","text":"test"},timeout=10)
            assert denied.status_code==401
            failed = requests.post(path,headers=headers[0],data={"mode":"text"},
                                   files={"file":("broken.docx",b"not a document")},timeout=15)
            assert failed.status_code==400 and failed.headers.get("X-Request-ID")
            def send(i):
                start = time.monotonic()
                r = requests.post(path,headers=headers[i%2],data={"mode":"text"},
                                  files={"file":("retry.txt",sample)},timeout=40)
                r.raise_for_status()
                p = r.json()
                assert p["saved"] and p["request_id"]==r.headers["X-Request-ID"]
                return p["id"],p["request_id"],round(time.monotonic()-start,3)
            with ThreadPoolExecutor(max_workers=4) as pool:
                outputs = list(pool.map(send,range(8)))
            assert len({r[1] for r in outputs})==len(outputs)
            for owner in (0,1):
                history=requests.get(address+"/api/v2/history",headers=headers[owner],timeout=15)
                history.raise_for_status()
                assert {r["id"] for r in history.json()["items"]} == {r[0] for r in outputs[owner::2]}
            isolated = requests.get(address+"/api/v2/reports/"+outputs[0][0],headers=headers[1],timeout=15)
            assert isolated.status_code==404
            metrics=dict(successes=len(outputs),concurrent_clients=4,authenticated_accounts=2,
                         unauthorized_status=denied.status_code,malformed_document_status=failed.status_code,
                         cross_account_status=isolated.status_code,seconds=sorted(t for _,_,t in outputs),
                         scope="Loopback and SQLite. Hosted Supabase, internet traffic and load capacity unmeasured.")
        finally:
            server.should_exit=True
            runner.join(timeout=15)
    (ROOT/"evaluation/local_release_trial.json").write_text(json.dumps(metrics,indent=2)+"\n")


if __name__=="__main__":
    main()
