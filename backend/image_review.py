"""Privacy-preserving image inspection and offline retrieval from indexed public examples."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, ImageOps

INDEX=Path(__file__).parent/'resources/image_fingerprints.json'
LOCK=Lock()
BASE=INDEX.parents[2]/'artifacts/experiments'
POLICY=BASE/'image-v53/policy.json'
MODEL=BASE/'image-v52/full/candidate.joblib'
NAME='AI image V5.3'


def primary_enabled():
    # A checkout with only the public weights can still use the original detector.
    choice=os.getenv('CLAIMVEN_IMAGE_PRIMARY','auto')
    return choice=='5.3' or (choice=='auto' and POLICY.is_file())


@lru_cache(maxsize=1)
def policy():
    data=POLICY.read_bytes()
    if sha256(data).hexdigest()!='0ca6329abd07c1fb3265cdc1cd6fc12c61c447eb91aafa1d02465bf3f67923ca':
        raise ValueError('Unexpected V5.3 policy')
    return json.loads(data)


def fingerprint(raw):
    import cv2
    with Image.open(BytesIO(raw)) as im:
        thumb=ImageOps.exif_transpose(im).convert('L').resize((32,32),Image.Resampling.LANCZOS)
    block=cv2.dct(np.float32(thumb))[:8,:8]
    bits=np.packbits(block>np.median(block))
    return int.from_bytes(bits.tobytes(),'big')


def _ai_disclosure(packet):
    """Read an XMP AIGC declaration, never exposing free text or tracking IDs."""
    if not isinstance(packet, bytes) or not 0 < len(packet) <= 256*1024:
        return None
    from lxml import etree
    # OnePlus Gallery uses its own namespace for the GB 45438 Annex E fields.
    keys = ('{Gallery_ai_logo_tag}AIGC', '{http://www.tc260.org.cn/ns/AIGC/1.0/}AIGC')
    try:
        parser = etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True)
        root = etree.fromstring(packet, parser)
        if root.getroottree().docinfo.doctype:
            return None
        values = []
        for node in root.iter('{http://www.w3.org/1999/02/22-rdf-syntax-ns#}Description'):
            values.extend(node.get(k) for k in keys if k in node.attrib)
            values.extend(child.text for child in node if child.tag in keys)
        if len(values) != 1 or not values[0] or len(values[0]) > 8192:
            return None
        fields = json.loads(values[0])
        if isinstance(fields, dict):
            fields = fields.get('AIGC', fields)
        if not isinstance(fields, dict) or str(fields.get('Label')) != '1':
            return None
        producer = fields.get('ContentProducer')
        if not isinstance(producer, str) or not producer.strip():
            return None
        return dict(source='XMP AIGC', verified=False,
                    producer='OnePlus' if producer.strip().upper() == 'ONEPLUS' else None)
    except (etree.XMLSyntaxError, ValueError, RecursionError, LookupError):
        return None


def metadata(raw):
    with Image.open(BytesIO(raw)) as im:
        result=dict(width=im.width,height=im.height,format=im.format,exif='unknown')
        disclosure = _ai_disclosure(im.info.get('xmp'))
        if disclosure:
            result['ai_disclosure'] = disclosure
        try:
            tags=im.getexif()
            result.update(exif='present' if tags else 'absent',
                          camera_tag=bool(tags.get(271) or tags.get(272)),
                          software_tag=bool(tags.get(305)))
        except (OSError,ValueError,TypeError,SyntaxError,KeyError):
            result['exif']='unreadable'
    return result


def lookup(raw,sources):
    if not INDEX.exists():
        return None
    hashes=json.loads(INDEX.read_text())
    value=fingerprint(raw)
    candidates=sorted(((value^int(h,16)).bit_count(),k) for k,h in hashes.items()
                      if k in sources and sources[k]['kind']=='image')
    if not candidates or candidates[0][0]>5:
        return None
    distance,key=candidates[0]
    item=sources[key]
    return dict(title=item['title'],url=item['page'],source=item['publisher'],
                kind='Visual source lead',match_method='perceptual_hash',hash_distance=distance,
                passage='Similar appearance to an indexed publisher example. Compare the source manually. This cannot establish origin or authorship.')


@lru_cache(maxsize=1)
def candidate():
    from evaluation.image_v52_predict import Candidate
    config=policy()
    if sha256(MODEL.read_bytes()).hexdigest()!=config['model_sha256']:
        raise ValueError('Unexpected model revision')
    net=Candidate()
    net.bundle=(*net.bundle[:2],config['low'],config['high'])
    return net


def primary_signal(raw):
    base=dict(id='image_ai',name=NAME,version='5.3',qualified=False)
    with Image.open(BytesIO(raw)) as im:
        if (getattr(im,'is_animated',False) or min(im.size)<16 or
                max(im.size)>8*min(im.size) or len(raw)>20*1024*1024):
            return dict(base,status='unsupported_input',probability=None,verdict='Inconclusive',
                        explanation='V5.3 requires a still image up to 20 MiB, at least 16 pixels on each side and an aspect ratio up to 8:1.')
    config=policy()
    with LOCK:
        result=candidate().inspect(raw)
    score=float(result['model_score'])
    if not 0<=score<=1:
        raise ValueError('Invalid V5.3 score')
    low,high=config['low'],config['high']
    if score>high:
        verdict,relation='Likely AI-generated',f'above the AI threshold of {high:.2%}'
    elif score<low:
        verdict,relation='Likely photographic',f'below the photographic threshold of {low:.2%}'
    else:
        verdict,relation='Inconclusive',f'within the inconclusive range of {low:.2%} to {high:.2%}'
    return dict(base,status='analyzed',verdict=verdict,probability=score,model_score=score,
                revision=config['model_sha256'],thresholds=dict(low=low,high=high),
                explanation=f'V5.3 scored this image {score:.2%}, {relation}. This score is experimental and does not measure the probability of AI use.')


def research(raw):
    if os.getenv('CLAIMVEN_IMAGE_RESEARCH')!='1':
        return None
    try:
        with LOCK:
            result=candidate().inspect(raw)
        return dict(result,version='5.3',status='experimental')
    except Exception:
        return dict(version='5.3',status='unavailable',qualified=False)


def web_matches(raw):
    """Explicit opt-in only. Send a bounded JPEG with all embedded metadata removed."""
    import base64
    from urllib.parse import urlsplit
    import requests
    key=os.getenv('CLAIMVEN_VISION_KEY','').strip()
    if not key:
        return 'unavailable',[]
    try:
        with Image.open(BytesIO(raw)) as im:
            rgb=ImageOps.exif_transpose(im).convert('RGB')
        rgb.thumbnail((1024,1024))
        rgb.info.clear()
        buf=BytesIO()
        rgb.save(buf,format='JPEG',quality=85)
        query={'image':{'content':base64.b64encode(buf.getvalue()).decode('ascii')},
               'features':[{'type':'WEB_DETECTION','maxResults':5}]}
        response=requests.post('https://vision.googleapis.com/v1/images:annotate',
            headers={'X-Goog-Api-Key':key},json={'requests':[query]},timeout=(4,12),allow_redirects=False)
        response.raise_for_status()
        result=response.json()['responses'][0]
        if 'error' in result or 'webDetection' not in result:
            return 'unavailable',[]
        pages=result['webDetection'].get('pagesWithMatchingImages',[])
        matches=[]
        for page in pages[:5]:
            url=page.get('url','')
            parsed=urlsplit(url)
            if parsed.scheme!='https' or not parsed.hostname or parsed.username or len(url)>2048:
                continue
            matches.append(dict(title='Possible image match on '+parsed.hostname,source=parsed.hostname,
                url=url,kind='Google Cloud Vision web match',match_method='web_detection',
                passage='A matching image may appear on this page. Publication order, authorship and caption are unverified.'))
        return ('matches' if matches else 'no_match'),matches
    except (requests.RequestException,OSError,ValueError,IndexError,AttributeError,KeyError,TypeError):
        return 'unavailable',[]
