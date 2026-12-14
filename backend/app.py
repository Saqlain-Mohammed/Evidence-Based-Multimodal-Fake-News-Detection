"""ClaimVen research server. All inference uses real-data v2 checkpoints."""
from contextlib import asynccontextmanager
import logging
import time
import uuid
import os
from pathlib import Path

# Small inference batches share the CPU with concurrent analyses.
os.environ.setdefault('OMP_NUM_THREADS','2')
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse, JSONResponse
from accounts import OWNER, account_db, authenticate
from fastapi.staticfiles import StaticFiles
from workbench import router, registry, warm_models, direct_upload_limit, video_generation_enabled, voice_enabled
import cloud_accounts
import news_ai
import news_search

ROOT=Path(__file__).resolve().parents[1]


@asynccontextmanager
async def lifespan(app):
    default = '0' if cloud_accounts.on_vercel() else '1'
    if os.getenv('VERITAS_WARM_MODELS', default) == '1':
        await run_in_threadpool(warm_models)
    yield


app=FastAPI(lifespan=lifespan,title='ClaimVen content verification',version='3.0.0',
    description='Independent models trained from scratch. Research signals, not proof of authenticity. Local single-user server; do not expose publicly without authentication.')
app.add_middleware(CORSMiddleware,
    allow_origin_regex=r'^(https?://(localhost|127\.0\.0\.1)(:\d+)?|chrome-extension://[a-p]+|moz-extension://[a-zA-Z0-9-]+)$',
    allow_methods=['GET','POST','DELETE'],allow_headers=['Content-Type','Authorization'])


@app.get('/api/config', include_in_schema=False)
def public_config():
    config = cloud_accounts.settings()
    return JSONResponse({
        'supabase': {'url': config[0], 'key': config[1]} if config else None,
        'guest_analysis': cloud_accounts.on_vercel() and os.getenv('VERITAS_REQUIRE_SUPABASE') != '1',
        'local_token': not config and account_db() is not None,
        'dropbox_key': os.getenv('DROPBOX_APP_KEY', '').strip(),
        'news_ai_review': news_ai.enabled(),
        'news_ai_provider': news_ai.provider(),
        'news_search_configured': news_search.configured(),
        'generative_assistant': news_ai.provider() == 'ollama' or bool(os.getenv('VERITAS_ASSISTANT_MODEL', '').strip()),
        'history_available': bool(config) or not cloud_accounts.on_vercel(),
        'image_web_search': bool(config and os.getenv('CLAIMVEN_VISION_KEY','').strip()),
        'video_generation': video_generation_enabled(),
        'voice_generation': voice_enabled(),
        'upload_limit_bytes': direct_upload_limit(),
        'ai_upload_limit_bytes': 20_000_000 if config else min(20_000_000, direct_upload_limit()),
    }, headers={'Cache-Control': 'no-store'})


@app.middleware('http')
async def identify(request, call_next):
    route = request.url.path
    if not route.startswith('/api/v2/') or request.method == 'OPTIONS':
        return await call_next(request)
    authorization = request.headers.get('Authorization', '')
    cloud_handle = None
    local_handle = None
    try:
        config = cloud_accounts.settings()
        guest = (cloud_accounts.on_vercel() and os.getenv('VERITAS_REQUIRE_SUPABASE') != '1'
                 and not authorization and route in {'/api/v2/analyze', '/api/v2/assistant'})
        if config and not guest and route not in {'/api/v2/models', '/api/v2/datasets'}:
            session = await run_in_threadpool(cloud_accounts.authenticate, authorization)
            cloud_handle = cloud_accounts.SESSION.set(session)
        elif not config and cloud_accounts.on_vercel() and route.startswith('/api/v2/reports/'):
            raise HTTPException(404, 'Report not found.')
        elif not config and (path := account_db()) is not None:
            owner = await run_in_threadpool(authenticate, path, authorization)
            if owner is None:
                raise HTTPException(401, 'A valid workspace access token is required.')
            local_handle = OWNER.set(owner)
        response = await call_next(request)
        response.headers['Cache-Control'] = 'no-store'
        return response
    except HTTPException as exc:
        return JSONResponse({'detail': exc.detail}, status_code=exc.status_code,
                            headers={'Cache-Control': 'no-store'})
    finally:
        if cloud_handle is not None:
            cloud_accounts.SESSION.reset(cloud_handle)
        if local_handle is not None:
            OWNER.reset(local_handle)


@app.middleware('http')
async def browser_security_headers(request, call_next):
    response = await call_next(request)
    response.headers.setdefault('X-Content-Type-Options', 'nosniff')
    response.headers.setdefault('Referrer-Policy', 'strict-origin-when-cross-origin')
    return response


@app.middleware('http')
async def trace_analysis(request, call_next):
    if request.url.path not in ('/api/v2/analyze', '/api/v2/jobs') or request.method != 'POST':
        return await call_next(request)
    request.state.analysis_id = uuid.uuid4().hex
    started = time.monotonic()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers['X-Request-ID'] = request.state.analysis_id
        return response
    finally:
        logging.getLogger('uvicorn.error').info(
            'analysis request_id=%s stage=request http_status=%d duration_ms=%d',
            request.state.analysis_id, status, round((time.monotonic() - started) * 1000))


app.include_router(router)

@app.get('/api/health')
def health():
    rows=registry()
    return {'status':'ok','version':'3.0.0','device':'CPU','trained_models':sum(r['status']=='ready' for r in rows),
        'models':{r['id']:r['status'] for r in rows},'synthetic_models_used':False}

@app.get('/api/stats',include_in_schema=False)
def stats(): return RedirectResponse('/api/v2/models')

@app.get('/')
def index():
    return FileResponse(ROOT/'frontend/index.html', headers={
        'Cache-Control': 'no-cache',
        'Content-Security-Policy': "frame-ancestors 'self'; base-uri 'self'; object-src 'none'",
    })


@app.get('/index.html', include_in_schema=False)
@app.get('/frontend/index.html', include_in_schema=False)
@app.get('/static/index.html', include_in_schema=False)
def workspace_redirect():
    return RedirectResponse('/', headers={'Cache-Control': 'no-cache'})

app.mount('/static',StaticFiles(directory=ROOT/'frontend'),name='static')

if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8000)
