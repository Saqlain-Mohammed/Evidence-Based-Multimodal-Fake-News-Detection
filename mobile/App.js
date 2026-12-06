import React, {useEffect, useRef, useState} from 'react';
import {ActivityIndicator, Alert, BackHandler, Linking, Pressable, StyleSheet, Text, View} from 'react-native';
import {SafeAreaProvider, SafeAreaView} from 'react-native-safe-area-context';
import {StatusBar} from 'expo-status-bar';
import {File, Paths} from 'expo-file-system';
import * as Sharing from 'expo-sharing';
import {WebView} from 'react-native-webview';

const origin = 'https://claimven.tech';
const bridge = `
(() => {
  if (location.origin !== '${origin}' || window.claimVenMobileReady) return;
  window.claimVenMobileReady = true;
  const send = (type, data) => window.ReactNativeWebView.postMessage(JSON.stringify({type, ...data}));
  const theme = () => send('theme', {value: document.documentElement.dataset.theme});
  new MutationObserver(theme).observe(document.documentElement, {attributes: true, attributeFilter: ['data-theme']});
  theme();
  const click = HTMLAnchorElement.prototype.click;
  HTMLAnchorElement.prototype.click = function () {
    if (!/^claimven-[a-f0-9]{32}\\.json$/.test(this.download) || !this.href.startsWith('blob:')) return click.call(this);
    const name = this.download;
    fetch(this.href).then(response => response.blob()).then(async blob => {
      if (blob.size > 10000000) throw new Error('Report exceeds export size');
      send('report', {name, payload: await blob.text()});
    }).catch(() => send('export-error', {}));
  };
})();
true;
`;

function openExternal(url) {
  if (/^https:\/\//i.test(url)) {
    Linking.openURL(url).catch(() => Alert.alert('Could not open the link', 'Try opening it in your browser.'));
  }
}

function Studio() {
  const web = useRef(null);
  const canGoBack = useRef(false);
  const [light, setLight] = useState(false);
  const [loading, setLoading] = useState(true);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const back = BackHandler.addEventListener('hardwareBackPress', () => {
      if (!canGoBack.current) return false;
      web.current?.goBack();
      return true;
    });
    return () => back.remove();
  }, []);

  async function receive({nativeEvent}) {
    if (!nativeEvent.url?.startsWith(origin + '/')) return;
    try {
      const message = JSON.parse(nativeEvent.data);
      if (message.type === 'theme') setLight(message.value === 'light');
      if (message.type === 'export-error') throw new Error('Export failed');
      if (message.type === 'report' && /^claimven-[a-f0-9]{32}\.json$/.test(message.name)
          && typeof message.payload === 'string' && message.payload.length <= 10000000) {
        if (!(await Sharing.isAvailableAsync())) throw new Error('Sharing unavailable');
        const file = new File(Paths.cache, message.name);
        file.create({overwrite:true});
        try {
          file.write(message.payload);
          await Sharing.shareAsync(file.uri, {mimeType:'application/json', UTI:'public.json'});
        } finally {
          file.delete();
        }
      }
    } catch {
      Alert.alert('Could not export the report', 'Try again from the report.');
    }
  }

  const backgroundColor = light ? '#f6f7f9' : '#0B0D12';
  return (
    <SafeAreaView style={[styles.screen,{backgroundColor}]}>
      <StatusBar style={light ? 'dark' : 'light'} />
      {failed ? (
        <View style={styles.center}>
          <Text style={[styles.heading,{color:light ? '#191D26' : '#fff'}]}>ClaimVen couldn’t load</Text>
          <Text style={[styles.copy,{color:light ? '#434B5D' : '#c9ced9'}]}>Check your internet connection and try again.</Text>
          <Pressable accessibilityRole="button" style={styles.button} onPress={() => {
            setFailed(false);
            setLoading(true);
            setAttempt(value => value + 1);
          }}><Text style={styles.buttonText}>Try again</Text></Pressable>
        </View>
      ) : (
        <WebView
          key={attempt}
          ref={web}
          source={{uri:origin + '/'}}
          style={{backgroundColor}}
          originWhitelist={['*']}
          mixedContentMode="never"
          allowFileAccess={false}
          allowsInlineMediaPlayback
          allowsBackForwardNavigationGestures
          injectedJavaScript={bridge}
          onMessage={receive}
          onOpenWindow={({nativeEvent}) => openExternal(nativeEvent.targetUrl)}
          onShouldStartLoadWithRequest={request => {
            if (request.url === origin || request.url.startsWith(origin + '/')) return true;
            if (request.isTopFrame !== false) openExternal(request.url);
            return false;
          }}
          onNavigationStateChange={state => { canGoBack.current = state.canGoBack; }}
          onLoadEnd={() => setLoading(false)}
          onError={() => setFailed(true)}
          onHttpError={({nativeEvent}) => {
            if (nativeEvent.url === origin + '/') setFailed(true);
          }}
        />
      )}
      {loading && !failed && <View pointerEvents="none" style={styles.loader}><ActivityIndicator color="#C8102E" /></View>}
    </SafeAreaView>
  );
}

export default function App() {
  return <SafeAreaProvider><Studio /></SafeAreaProvider>;
}

const styles = StyleSheet.create({
  screen:{flex:1},
  center:{flex:1,alignItems:'center',justifyContent:'center',padding:24,gap:12},
  heading:{fontSize:24,fontWeight:'700'},
  copy:{textAlign:'center',fontSize:16},
  button:{backgroundColor:'#C8102E',borderRadius:12,paddingHorizontal:22,paddingVertical:14},
  buttonText:{color:'#fff',fontWeight:'700'},
  loader:{...StyleSheet.absoluteFillObject,alignItems:'center',justifyContent:'center'}
});
