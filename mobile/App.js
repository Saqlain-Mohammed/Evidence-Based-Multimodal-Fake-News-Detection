import React, {useEffect, useRef, useState} from 'react';
import {ActivityIndicator, Alert, BackHandler, Image, Keyboard, Linking, Pressable, ScrollView, StyleSheet, Text, View} from 'react-native';
import {SafeAreaProvider, SafeAreaView} from 'react-native-safe-area-context';
import {StatusBar} from 'expo-status-bar';
import {File, Paths} from 'expo-file-system';
import * as Sharing from 'expo-sharing';
import Feather from '@expo/vector-icons/Feather';
import {WebView} from 'react-native-webview';
import {createBridge} from './presentation';

const ORIGIN = 'https://claimven.tech';
const BRIDGE = createBridge(ORIGIN);
const SOURCE = {uri:ORIGIN + '/#news'};
const PALETTES = {
  dark:{bg:'#0B0D12',surface:'#191D26',raised:'#222835',text:'#F5F6FA',muted:'#ADB5C5',line:'#303747',accent:'#FF8194',tint:'#321A24'},
  light:{bg:'#F6F7FA',surface:'#FFFFFF',raised:'#EBEEF4',text:'#191D26',muted:'#566175',line:'#D9DFE9',accent:'#A80D29',tint:'#FCE7EC'},
};
const DETECTORS = [
  {key:'text',icon:'type',name:'Text',detail:'Writing & reference overlap'},
  {key:'image',icon:'image',name:'Image',detail:'Generation & editing signals'},
  {key:'video',icon:'video',name:'Video',detail:'Frames & deepfake signals'},
  {key:'audio',icon:'mic',name:'Audio',detail:'Voice & audio authenticity'},
];
const TABS = [{key:'home',icon:'home',name:'Home'},{key:'check',icon:'aperture',name:'Check'},{key:'history',icon:'clock',name:'History'},{key:'account',icon:'user',name:'Account'}];
function Icon({name,color,size=22}) { return <Feather name={name} size={size} color={color} accessible={false}/>; }
function Touch({children,style,...props}) { return <Pressable accessibilityRole="button" {...props} style={({pressed}) => [style,pressed && {opacity:.7}]}>{children}</Pressable>; }
function Home({colors:c,go}) {
  return <ScrollView contentContainerStyle={s.home} showsVerticalScrollIndicator={false}>
    <View style={s.homeHeading}><Text style={[s.overline,{color:c.accent}]}>YOUR VERIFICATION WORKSPACE</Text><Text accessibilityRole="header" style={[s.heroTitle,{color:c.text}]}>Look closer.{'\n'}Know more.</Text><Text style={[s.body,{color:c.muted}]}>Check a claim or inspect content for signs of AI and editing.</Text></View>
    <Touch accessibilityLabel="Verify a news claim" onPress={() => go('#news')} style={[s.newsCard,{backgroundColor:c.surface,borderColor:c.line}]}>
      <View style={s.row}><View style={[s.iconBadge,{backgroundColor:c.tint}]}><Icon name="file-text" color={c.accent}/></View><View style={[s.pill,{backgroundColor:c.raised}]}><Text style={[s.small,{color:c.muted}]}>NEWS & CLAIMS</Text></View></View>
      <Text style={[s.cardTitle,{color:c.text}]}>Is there evidence?</Text><Text style={[s.body,{color:c.muted}]}>Compare a claim with published sources.</Text><View style={[s.cardAction,{borderTopColor:c.line}]}><Text style={[s.actionLabel,{color:c.accent}]}>Verify a claim</Text><Icon name="arrow-right" color={c.accent}/></View>
    </Touch>
    <View style={s.sectionHeading}><Text accessibilityRole="header" style={[s.sectionTitle,{color:c.text}]}>Inspect AI content</Text><Text style={[s.small,{color:c.muted}]}>4 detectors</Text></View>
    <View style={s.grid}>{DETECTORS.map(d => <Touch key={d.key} accessibilityLabel={`Analyze ${d.name.toLowerCase()}`} onPress={() => go('#ai/'+d.key)} style={[s.detectorCard,{backgroundColor:c.surface,borderColor:c.line}]}><View style={s.row}><Icon name={d.icon} color={c.accent}/><Icon name="arrow-up-right" size={17} color={c.muted}/></View><Text style={[s.detectorTitle,{color:c.text}]}>{d.name}</Text><Text style={[s.small,{color:c.muted,lineHeight:19}]}>{d.detail}</Text></Touch>)}</View>
    <Touch onPress={() => go('#history')} style={[s.historyLink,{backgroundColor:c.surface,borderColor:c.line}]}><Icon name="clock" color={c.muted}/><View style={{flex:1}}><Text style={[s.actionLabel,{color:c.text}]}>Your analysis history</Text><Text style={[s.small,{color:c.muted,marginTop:4}]}>Return to saved reports</Text></View><Icon name="chevron-right" color={c.muted}/></Touch>
    <View style={[s.note,{borderColor:c.line}]}><Icon name="info" size={18} color={c.muted}/><Text style={[s.small,{color:c.muted,flex:1,lineHeight:20}]}>Model signals are not proof. Review the evidence and limitations in every report.</Text></View>
    <Touch onPress={() => go('#models')} style={s.benchmarkLink}><Text style={[s.small,{color:c.accent}]}>Explore model benchmarks</Text><Icon name="arrow-up-right" size={16} color={c.accent}/></Touch>
  </ScrollView>;
}
function Studio() {
  const web = useRef(null), pending = useRef({type:'navigate',route:'#news'}), tabRef = useRef('home');
  const [tab,setTab] = useState('home'), [route,setRoute] = useState('#news'), [light,setLight] = useState(false);
  const [ready,setReady] = useState(false), [failed,setFailed] = useState(false), [attempt,setAttempt] = useState(0), [keyboard,setKeyboard] = useState(false);
  const c = light ? PALETTES.light : PALETTES.dark;
  function selectTab(value) { tabRef.current=value; setTab(value); }
  function command(value) { pending.current=value; if(ready) web.current?.injectJavaScript(`window.claimVenCommand?.(${JSON.stringify(value)}); true;`); }
  function go(next) { selectTab(next === '#history' || next.startsWith('#report/') ? 'history' : 'check'); setRoute(next); command({type:'navigate',route:next}); }
  function navigate(key) {
    Keyboard.dismiss();
    if(key === 'home') { selectTab('home'); return; }
    if(key === 'account') { selectTab('account'); command({type:'account'}); return; }
    go(key === 'history' ? '#history' : route.startsWith('#ai/') || route === '#news' ? route : '#news');
  }
  useEffect(() => {
    const back=BackHandler.addEventListener('hardwareBackPress',() => {
      if(tabRef.current === 'home') return false;
      if(web.current) web.current.injectJavaScript('window.claimVenBack ? window.claimVenBack() : window.ReactNativeWebView.postMessage(JSON.stringify({type:"back"})); true;');
      else selectTab('home');
      return true;
    });
    const show=Keyboard.addListener('keyboardDidShow',() => setKeyboard(true));
    const hide=Keyboard.addListener('keyboardDidHide',() => setKeyboard(false));
    return () => { back.remove(); show.remove(); hide.remove(); };
  },[]);
  useEffect(() => { if(ready) web.current?.injectJavaScript(`window.claimVenCommand?.(${JSON.stringify(pending.current)}); true;`); },[ready]);
  useEffect(() => {
    if(ready || failed) return;
    const timer=setTimeout(() => setFailed(true),45000);
    return () => clearTimeout(timer);
  },[ready,failed,attempt]);
  async function receive({nativeEvent}) {
    // Android's WebMessageListener supplies an origin; iOS supplies the page URL.
    try { if(new URL(nativeEvent.url).origin !== ORIGIN) return; } catch { return; }
    try {
      const message=JSON.parse(nativeEvent.data);
      if(message.type === 'ready') { setReady(true); setFailed(false); }
      if(message.type === 'theme') setLight(message.value === 'light');
      if(message.type === 'back') selectTab('home');
      if(message.type === 'route') {
        setRoute(message.value);
        if(message.value === '#home' || !message.value) selectTab('home');
        else if(message.value.startsWith('#history') || message.value.startsWith('#report/')) selectTab('history');
        else if(message.value === '#login' || message.value === '#signup') selectTab('account');
        else selectTab('check');
      }
      if(message.type === 'export-error') throw new Error('Export failed');
      if(message.type === 'report' && /^claimven-[a-f0-9]{32}\.json$/.test(message.name) && typeof message.payload === 'string' && message.payload.length <= 10000000) {
        if(!(await Sharing.isAvailableAsync())) throw new Error('Sharing unavailable');
        const file=new File(Paths.cache,message.name); file.create({overwrite:true});
        try { file.write(message.payload); await Sharing.shareAsync(file.uri,{mimeType:'application/json',UTI:'public.json'}); } finally { file.delete(); }
      }
    } catch { Alert.alert('Could not export the report','Try again from the report.'); }
  }
  function external(url) { if(/^https:\/\//i.test(url)) Linking.openURL(url).catch(() => Alert.alert('Could not open the link','Try opening it in your browser.')); }
  function retry() { setFailed(false); setReady(false); setAttempt(value => value+1); }
  const title=tab === 'check' ? 'Check content' : tab === 'history' ? 'Your reports' : 'Your account';
  return <SafeAreaView style={[s.screen,{backgroundColor:c.bg}]} edges={['top','bottom']}>
    <StatusBar style={light ? 'dark' : 'light'}/>
    <View style={[s.header,{borderBottomColor:c.line}]}>
      {tab === 'home' ? <View style={s.brand}><Image source={require('./assets/icon.png')} style={s.logo} accessibilityLabel="ClaimVen logo"/><Text style={[s.brandName,{color:c.text}]}>ClaimVen</Text></View> : <View style={s.brand}><Touch accessibilityLabel="Back to home" onPress={() => selectTab('home')} style={s.iconButton}><Icon name="arrow-left" color={c.text}/></Touch><Text accessibilityRole="header" style={[s.headerTitle,{color:c.text}]}>{title}</Text></View>}
      <Touch accessibilityLabel={light ? 'Switch to dark theme' : 'Switch to light theme'} disabled={!ready} accessibilityState={{disabled:!ready}} onPress={() => web.current?.injectJavaScript('window.claimVenCommand?.({type:"theme"}); true;')} style={[s.iconButton,{backgroundColor:c.surface,opacity:ready ? 1 : .4}]}><Icon name={light ? 'moon' : 'sun'} size={20} color={c.text}/></Touch>
    </View>
    <View style={s.content}>
      {tab === 'home' && <Home colors={c} go={go}/>}
      <View style={tab === 'home' ? s.hiddenWeb : s.content} accessibilityElementsHidden={tab === 'home'} importantForAccessibility={tab === 'home' ? 'no-hide-descendants' : 'auto'}>
        {!failed && <WebView key={attempt} ref={web} source={SOURCE} style={{backgroundColor:c.bg}} originWhitelist={['*']} mixedContentMode="never" allowFileAccess={false} allowsInlineMediaPlayback injectedJavaScript={BRIDGE} onMessage={receive} onOpenWindow={({nativeEvent}) => external(nativeEvent.targetUrl)} onShouldStartLoadWithRequest={request => {
          if(request.url === ORIGIN || request.url.startsWith(ORIGIN+'/')) return true;
          if(request.isTopFrame !== false) external(request.url);
          return false;
        }} onError={() => setFailed(true)} onHttpError={({nativeEvent}) => { if(nativeEvent.url.split('#')[0] === ORIGIN+'/') setFailed(true); }} onRenderProcessGone={() => setFailed(true)} onContentProcessDidTerminate={() => setFailed(true)}/>}
        {!ready && !failed && <View style={[s.overlay,{backgroundColor:c.bg}]}><ActivityIndicator size="large" color={c.accent}/><Text style={[s.actionLabel,{color:c.text}]}>Opening your workspace</Text><Text style={[s.body,{color:c.muted,textAlign:'center'}]}>Connecting to ClaimVen securely.</Text></View>}
        {failed && <View style={[s.overlay,{backgroundColor:c.bg}]}><Icon name="wifi-off" size={32} color={c.accent}/><Text style={[s.cardTitle,{color:c.text}]}>Connection interrupted</Text><Text style={[s.body,{color:c.muted,textAlign:'center'}]}>Check your connection, then try again.</Text><Touch onPress={retry} style={s.retry}><Text style={s.retryText}>Reconnect</Text></Touch></View>}
      </View>
    </View>
    {!keyboard && <View accessibilityRole="tablist" style={[s.tabBar,{backgroundColor:c.surface,borderTopColor:c.line}]}>{TABS.map(item => <Pressable key={item.key} accessibilityRole="tab" accessibilityLabel={item.name} accessibilityState={{selected:tab === item.key}} onPress={() => navigate(item.key)} style={({pressed}) => [s.tab,pressed && {opacity:.65}]}><View style={[s.tabIcon,tab === item.key && {backgroundColor:c.tint}]}><Icon name={item.icon} color={tab === item.key ? c.accent : c.muted}/></View><Text style={[s.tabLabel,{color:tab === item.key ? c.accent : c.muted}]}>{item.name}</Text></Pressable>)}</View>}
  </SafeAreaView>;
}
export default function App() { return <SafeAreaProvider><Studio/></SafeAreaProvider>; }
const s=StyleSheet.create({
  screen:{flex:1},content:{flex:1},hiddenWeb:{position:'absolute',width:'100%',height:0,overflow:'hidden',opacity:0},
  header:{minHeight:68,paddingHorizontal:16,paddingVertical:10,borderBottomWidth:StyleSheet.hairlineWidth,flexDirection:'row',alignItems:'center',justifyContent:'space-between',gap:12},brand:{flexDirection:'row',alignItems:'center',gap:10,flexShrink:1},logo:{width:34,height:34,borderRadius:10},brandName:{fontSize:22,fontWeight:'700',letterSpacing:-.6},headerTitle:{fontSize:20,fontWeight:'600',flexShrink:1},iconButton:{minWidth:48,minHeight:48,borderRadius:16,alignItems:'center',justifyContent:'center'},
  home:{padding:20,gap:18,paddingBottom:28,maxWidth:640,width:'100%',alignSelf:'center'},homeHeading:{gap:12,paddingVertical:8},overline:{fontSize:11,fontWeight:'700',letterSpacing:1.6},heroTitle:{fontSize:36,fontWeight:'700',letterSpacing:-1.1,lineHeight:42},body:{fontSize:15,lineHeight:23},small:{fontSize:13},newsCard:{padding:20,borderWidth:1,borderRadius:24,gap:12},row:{flexDirection:'row',justifyContent:'space-between',alignItems:'center',gap:8},iconBadge:{width:46,height:46,borderRadius:15,alignItems:'center',justifyContent:'center'},pill:{paddingHorizontal:10,paddingVertical:7,borderRadius:8},cardTitle:{fontSize:24,fontWeight:'700',letterSpacing:-.6},cardAction:{marginTop:6,paddingTop:16,borderTopWidth:1,flexDirection:'row',justifyContent:'space-between',alignItems:'center'},actionLabel:{fontSize:16,fontWeight:'600'},
  sectionHeading:{flexDirection:'row',justifyContent:'space-between',alignItems:'center',gap:8,marginTop:4},sectionTitle:{fontSize:19,fontWeight:'700'},grid:{flexDirection:'row',flexWrap:'wrap',gap:12},detectorCard:{width:'48%',flexGrow:1,padding:16,borderRadius:20,borderWidth:1,gap:8},detectorTitle:{fontSize:18,fontWeight:'600',marginTop:10},historyLink:{padding:16,borderRadius:18,borderWidth:1,flexDirection:'row',alignItems:'center',gap:14},note:{borderTopWidth:1,paddingTop:18,flexDirection:'row',gap:10},benchmarkLink:{minHeight:48,flexDirection:'row',alignItems:'center',justifyContent:'center',gap:8},
  tabBar:{flexDirection:'row',borderTopWidth:1,paddingHorizontal:8,paddingTop:6,paddingBottom:4},tab:{flex:1,alignItems:'center',justifyContent:'center',minHeight:62,gap:3},tabIcon:{paddingHorizontal:18,paddingVertical:6,borderRadius:20,overflow:'hidden'},tabLabel:{fontSize:12,fontWeight:'600'},overlay:{...StyleSheet.absoluteFill,alignItems:'center',justifyContent:'center',padding:28,gap:16},retry:{paddingHorizontal:24,paddingVertical:16,borderRadius:14,backgroundColor:'#C8102E'},retryText:{fontSize:16,fontWeight:'700',color:'#FFFFFF'},
});
