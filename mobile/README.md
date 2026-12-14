# ClaimVen mobile

The app has a native React Native home screen, header and four-tab navigation. The detector, report, history and account flows reuse the hosted workspace inside an app-specific presentation adapter. This is a hybrid app: analysis still requires an internet connection.

Only files in `mobile/` implement this presentation. No stylesheet or JavaScript on the public website is modified. The adapter in `presentation.js` is injected into the app's own WebView and provides compact touch controls, stacked reports and an account screen. It preserves existing authentication, input validation, uploads and report actions.

## Development

Run `npm ci` and `npm run android` (or `npm run ios`) in this directory. A native build environment is required. `npx expo export --platform android` checks the production JavaScript bundle.

The native shell uses safe areas, 48-point controls, labeled bottom tabs, system text scaling and keyboard-aware navigation. Light/dark preferences stay synchronized with the embedded workspace. Switching to Home keeps the workspace mounted so a draft remains available when returning to the same detector. Selecting a different detector follows the existing workspace's draft behavior.

External HTTPS sources open in the system browser. Google sign-in remains subject to the existing provider configuration. Camera/voice recording and OS inbound sharing are not added by this UI revision.

## Checks

From the repository root, run `python mobile/tests/presentation_smoke.py` with Python Playwright and Microsoft Edge installed. This checks the app adapter against the live workspace: detector navigation, touch targets, horizontal overflow, settings dismissal, theme synchronization and a guest text analysis. It creates screenshots under ignored `artifacts/mobile-ui/` and does not save reports or create accounts.

After rebuilding, install the APK on an Android device to verify the native shell, system file picker, keyboard, hardware back, connectivity recovery and recent reports. iOS compilation and physical-device testing require their own validation.


Version 1.1.0 uses the same hosted dispatcher as https://claimven.tech. The app does not ship weights, provider tokens or a connection to a local Ollama server. Check the deployed model list and the individual report for the actual detector version. The native shell keeps the detector form and report vertically stacked, including on tablets.
