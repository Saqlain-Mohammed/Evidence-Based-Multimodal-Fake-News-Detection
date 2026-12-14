"""Inspect embedded Content Credentials offline and report the verifier's trust state."""
import io
import json
import os
from pathlib import Path

MIMES = {".jpg":"image/jpeg", ".jpeg":"image/jpeg", ".png":"image/png", ".webp":"image/webp",
         ".mp4":"video/mp4", ".mov":"video/quicktime", ".wav":"audio/wav", ".m4a":"audio/mp4",
         ".mp3":"audio/mpeg"}


def audio_declaration(store, manifest):
    """Only report signed creation claims bound to this asset. Trust is separate."""
    state = store.get('validation_state')
    active = store.get('validation_results', {}).get('activeManifest', {})
    passed = {v['code'] for v in active.get('success', [])}
    failures = {v['code'] for v in active.get('failure', []) + store.get('validation_status', [])}
    if (state not in ('Valid', 'Trusted') or failures - {'signingCredential.untrusted'}
            or 'claimSignature.validated' not in passed
            or not passed.intersection({'assertion.dataHash.match', 'assertion.bmffHash.match'})):
        return None
    types = {'http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia',
             'https://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia'}
    for assertion in manifest.get('assertions', []):
        if assertion.get('label') not in ('c2pa.actions', 'c2pa.actions.v2'):
            continue
        for action in assertion.get('data', {}).get('actions', []):
            if action.get('action') == 'c2pa.created' and action.get('digitalSourceType') in types:
                # Never pass arbitrary manifest text into the report assistant.
                named = any(g.get('name') == 'ElevenLabs' for g in manifest.get('claim_generator_info', []))
                return {'source_type':'trainedAlgorithmicMedia', 'generator':'ElevenLabs' if named else None,
                        'signer_trusted':state == 'Trusted' and not failures}
    return None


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
            result = {"status":"embedded_manifest","validation_state":store.get("validation_state","Unknown"),
                    "validation_codes":[v["code"] for v in store.get("validation_status",[]) if v.get("code")][:24],
                    "declared_actions":actions[:16],"publisher_trust_configured":bool(anchor_file)}
            if mime.startswith('audio/'):
                declaration = audio_declaration(store, manifest)
                if declaration:
                    result['audio_generation'] = declaration
            return result
    except c2pa.C2paError as exc:
        category=str(exc).partition(":")[0]
        return {"status":{"ManifestNotFound":"no_embedded_manifest","Remote":"remote_manifest_unchecked",
                          "UnsupportedType":"format_unchecked"}.get(category,"validation_failed")}
    except (ValueError,TypeError,OSError,KeyError,AttributeError):
        return {"status":"verifier_unavailable"}
