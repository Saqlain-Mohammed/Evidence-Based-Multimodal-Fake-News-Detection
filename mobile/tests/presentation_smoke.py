"""App-only presentation smoke checks. Requires Python Playwright + Chromium.
Runs against the live public workspace without creating an account or saved reports.
"""
import json
import subprocess
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
bridge = subprocess.check_output(['node', '-e', "process.stdout.write(require('./mobile/presentation').createBridge('https://claimven.tech'))"], cwd=ROOT, text=True)
with sync_playwright() as p:
    browser = p.chromium.launch(channel="msedge")
    page = browser.new_page(viewport={'width':390,'height':670}, device_scale_factor=1)
    page.add_init_script('window.mobileMessages=[]; window.ReactNativeWebView={postMessage:m=>window.mobileMessages.push(JSON.parse(m))};')
    page.goto('https://claimven.tech/#news',wait_until='networkidle')
    page.evaluate(bridge)
    assert page.locator('#claimven-native-presentation').count() == 1
    assert not page.locator('.site-header').is_visible()
    page.locator('#history-menu summary').click()
    page.locator('#recent-reports').wait_for(state='visible')
    page.evaluate('window.claimVenBack()')
    assert not page.is_visible('#recent-reports')
    page.check('#news-options input[value=url]')
    page.click('#run')
    page.locator('#analysis-error').wait_for(state='visible')
    assert 'HTTPS' in page.inner_text('#analysis-error')
    page.uncheck('#news-options input[value=url]')
    for route in ['#news','#ai/text','#ai/image','#ai/video','#ai/audio']:
        page.evaluate('(route)=>window.claimVenCommand({type:"navigate",route})',route)
        page.locator('#run').wait_for(state='visible')
        page.wait_for_timeout(150)
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'),route
        assert page.locator('#run').bounding_box()['height'] >= 48
    page.evaluate('window.claimVenCommand({type:"account"})')
    page.locator('#profile-menu').wait_for(state='visible')
    assert page.locator('#profile-menu').bounding_box()['width'] >= 340
    page.locator('[data-account="settings"]').click()
    page.locator('#account-dialog').wait_for(state='visible')
    page.evaluate('window.claimVenBack()')
    page.locator('#account-dialog').wait_for(state='hidden')
    page.evaluate('window.claimVenCommand({type:"navigate",route:"#ai/text"})')
    before = page.locator('html').get_attribute('data-theme')
    page.evaluate('window.claimVenCommand({type:"theme"})')
    page.wait_for_function('(before)=>document.documentElement.dataset.theme!==before',arg=before)
    for width in [320,768]:
        page.set_viewport_size({'width':width,'height':670})
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    page.set_viewport_size({'width':390,'height':670})
    page.evaluate('window.claimVenCommand({type:"theme"})')
    page.wait_for_function('(before)=>document.documentElement.dataset.theme===before',arg=before)
    page.locator('textarea[required]').fill('The library staff met in the courtyard after the last patron left and wrote a list of books to order for next month. They agreed to ask local readers for suggestions before choosing the final titles.')
    page.locator('#run').click()
    page.locator('#result .dashboard-report').wait_for(state='visible',timeout=180000)
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    output=ROOT/'artifacts/mobile-ui'
    output.mkdir(parents=True,exist_ok=True)
    page.screenshot(path=str(output/'text-report.png'),full_page=True)
    page.evaluate('window.claimVenCommand({type:"navigate",route:"#ai/image"})')
    page.screenshot(path=str(output/'image-intake.png'),full_page=True)
    page.evaluate('window.claimVenCommand({type:"account"})')
    page.screenshot(path=str(output/'account.png'),full_page=True)
    print('PASS: five detector routes, 48px actions, no horizontal overflow, account settings/back, theme sync, live text report')
    browser.close()
