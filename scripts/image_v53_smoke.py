"""Smoke test the local UI with the research worker enabled and no external lookup."""
import subprocess
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[1]
origin='http://127.0.0.1:8163'
bridge=subprocess.check_output(['node','-e',f"process.stdout.write(require('./mobile/presentation').createBridge('{origin}'))"],cwd=ROOT,text=True)
with sync_playwright() as pw:
    browser=pw.chromium.launch(channel='msedge')
    for width in (1366,390):
        page=browser.new_page(viewport=dict(width=width,height=850))
        page.on('pageerror',lambda e:print('Page error',e,flush=True))
        page.add_init_script('window.ReactNativeWebView={postMessage:()=>{}};')
        page.goto(origin+'/#ai/image',wait_until='networkidle')
        if width==390:
            page.evaluate(bridge)
        page.locator('input[type=file]').set_input_files(ROOT/'data/public/c2pa/C.jpg')
        page.locator('#live').uncheck()
        with page.expect_response(lambda res:'/api/v2/analyze' in res.url,timeout=120000) as request:
            page.locator('#run').click()
        result=request.value.json()
        primary=result['signals'][0]
        print(width,request.value.status,primary['name'],result['verdict'],primary['model_score'],flush=True)
        assert primary['version']=='5.3' and result['verdict']==primary['verdict']
        assert 'image_research' not in result
        page.locator('.verdict h2').wait_for()
        assert page.locator('.verdict h2').inner_text()==result['verdict']
        assert 'V5.3' in page.locator('.probability-ring').inner_text()
        page.locator('.image-facts').wait_for(timeout=10000)
        assert 'Signer trust is unverified' in page.locator('.image-facts').inner_text()
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        page.locator('.image-facts').screenshot(path=str(ROOT/f'artifacts/experiments/image-v53/ui-{width}.png'))
        page.close()
    browser.close()
