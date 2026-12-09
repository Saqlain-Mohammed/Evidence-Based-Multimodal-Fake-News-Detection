"""Inspect embedded Content Credentials offline and report the verifier's trust state."""
import io
import json
import os
from pathlib import Path

MIMES = {".jpg":"image/jpeg", ".jpeg":"image/jpeg", ".png":"image/png", ".webp":"image/webp",
         ".mp4":"video/mp4", ".mov":"video/quicktime", ".wav":"audio/wav", ".m4a":"audio/mp4"}


def inspect(raw, suffix):
    mime=MIMES.get(suffix)
    if not mime:
        return {"status":"format_unchecked"}
    try:
        import c2pa
    except (OSError,ImportError):
        return {"status":"verifier_unavailable"}
    config={"verify":{"remote_manifest_fetch":False,"ocsp_fetch":False,"verify_cert_anchors":True}}
    anchor_file=os.getenv("CLAIMVEN_C2PA_TRUST_ANCHORS")
    try:
        if anchor_file:
            config["trust"]={"trust_anchors":Path(anchor_file).read_text(encoding="ascii")}
        settings=c2pa.Settings.from_dict(config)
        with c2pa.Context(settings) as context, c2pa.Reader(mime,io.BytesIO(raw),context=context) as reader:
            store=json.loads(reader.json())
            manifest=store.get("manifests",{}).get(store.get("active_manifest"),{})
            actions=[]
            for assertion in manifest.get("assertions",[]):
                if str(assertion.get("label","")).startswith("c2pa.actions"):
                    for action in assertion.get("data",{}).get("actions",[]):
                        if isinstance(action,dict) and isinstance(action.get("action"),str):
                            actions.append(action["action"][:96])
            return {"status":"embedded_manifest","validation_state":store.get("validation_state","Unknown"),
                    "validation_codes":[v["code"] for v in store.get("validation_status",[]) if v.get("code")][:24],
                    "declared_actions":actions[:16],"publisher_trust_configured":bool(anchor_file)}
    except c2pa.C2paError as exc:
        category=str(exc).partition(":")[0]
        return {"status":{"ManifestNotFound":"no_embedded_manifest","Remote":"remote_manifest_unchecked",
                          "UnsupportedType":"format_unchecked"}.get(category,"validation_failed")}
    except (ValueError,TypeError,OSError):
        return {"status":"verifier_unavailable"}
