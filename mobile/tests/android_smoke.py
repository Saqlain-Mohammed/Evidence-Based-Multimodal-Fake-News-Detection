"""Run after installing the rebuilt app on emulator-5582 (Android SDK required)."""
import os,re,subprocess,time,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
ADB=Path(os.environ['LOCALAPPDATA'])/'Android/Sdk/platform-tools/adb.exe'
SERIAL=os.environ.get('CLAIMVEN_ANDROID_SERIAL','emulator-5582')
OUT=ROOT/'artifacts/mobile-ui'
OUT.mkdir(parents=True,exist_ok=True)
def run(*args):
    return subprocess.check_output([str(ADB),'-s',SERIAL,*args],text=True,encoding='utf-8',errors='replace',timeout=30)
def nodes():
    run('shell','rm','-f','/sdcard/claimven-native.xml')
    result=run('shell','uiautomator','dump','/sdcard/claimven-native.xml')
    if 'dumped to' not in result: return []
    return list(ET.fromstring(run('exec-out','cat','/sdcard/claimven-native.xml')).iter('node'))
def find(label):
    for _ in range(12):
        found=next((n for n in nodes() if label in (n.get('text'),n.get('content-desc'))),None)
        if found is not None:return found
        time.sleep(1)
    raise AssertionError('Not found: '+label)
def tap(label):
    n=find(label);x,y,u,v=map(int,re.findall(r'\d+',n.get('bounds')))
    run('shell','input','tap',str((x+u)//2),str((y+v)//2))
def shot(name):
    (OUT/name).write_bytes(subprocess.check_output([str(ADB),'-s',SERIAL,'exec-out','screencap','-p']))
run('shell','am','force-stop','research.local.veritas')
run('shell','am','start','-W','-n','research.local.veritas/.MainActivity')
find('Verify a news claim');shot('native-home.png')
tap('Verify a news claim');find('News Detector');shot('native-news.png')
tap('Account');find('Preferences & privacy');shot('native-account.png')
tap('Preferences & privacy');find('Close account dialog')
run('shell','input','keyevent','4')
find('Preferences & privacy')
tap('History');find('Your reports')
tap('Home');tap('Analyze image');find('Image Detector');shot('native-image.png')
tap('Tap to choose a file')
time.sleep(2)
picker_nodes=[]
for _ in range(12):
    picker_nodes=nodes()
    if picker_nodes: break
    time.sleep(1)
shot('native-file-picker.png')
if any(n.get('package') == 'com.android.intentresolver' for n in picker_nodes):
    tap('Files')
    time.sleep(2)
    picker_nodes=nodes()
assert any(any(kind in n.get('package','') for kind in ['documentsui','providers.media','photopicker']) for n in picker_nodes), 'System file picker did not open'
run('shell','input','keyevent','4');find('Image Detector')
for label,title in [('Video','Video Detector'),('Audio','Audio Detector'),('Text','Text Detector'),('Image','Image Detector')]:
    tap(label);find(title)
tap('Switch to light theme');find('Switch to dark theme');shot('native-image-light.png')
tap('Switch to dark theme');find('Switch to light theme')
run('shell','input','keyevent','4');find('Verify a news claim')
print('PASS: installed native home, five detectors, four tabs, account dialog/back, theme sync, hardware back')
