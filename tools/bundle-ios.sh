#!/bin/bash
# Build JakOffline.app for iOS Simulator or physical iPhone on macOS.
#   tools/bundle-ios.sh sim     -> target/ios/sim/JakOffline.app
#   tools/bundle-ios.sh device  -> target/ios/device/JakOffline.app
set -euo pipefail
kind=${1:-sim}
id=${IOS_BUNDLE_ID:-dev.jakoffline.ios}
min=${IOS_MIN:-16.0}
root=$(cd "$(dirname "$0")/.." && pwd)
case "$kind" in
  sim) triple=aarch64-apple-ios-sim; platform=iPhoneSimulator; sdk_platform=iphonesimulator ;;
  device) triple=aarch64-apple-ios; platform=iPhoneOS; sdk_platform=iphoneos ;;
  *) echo "usage: $0 [sim|device]" >&2; exit 2 ;;
esac
export IPHONEOS_DEPLOYMENT_TARGET="$min"
export PATH="$HOME/.cargo/bin:$PATH"

llama_build="${JAK_LLAMA_BUILD:-$root/third_party/llama-build-ios-$kind}"
if [ "${JAK_ALLOW_NO_LLM:-0}" != "1" ] && [ ! -f "$llama_build/src/libllama.a" ]; then
  echo "ERROR: missing $llama_build/src/libllama.a — refusing to build iOS without embedded llama.cpp / CoreML ANE." >&2
  echo "Set JAK_ALLOW_NO_LLM=1 only if you explicitly want a router-only stub build." >&2
  exit 1
fi

(cd "$root" && cargo build --release -p jak-ios --target "$triple")

app="$root/target/ios/$kind/JakOffline.app"
rm -rf "$app" && mkdir -p "$app"
cp "$root/target/$triple/release/jak-ios" "$app/jak-ios"

data_dir="${JAK_DATA_DIR:-$root/data}"
cp "$data_dir/tj_offline.db" "$app/tj_offline.db"
cp "$data_dir/jakarta.pmtiles" "$app/jakarta.pmtiles"
# On physical iOS device, bundle CoreML ANE (Apple Neural Engine) Qwen3.5-0.8B v5 by default
# unless JAK_IOS_BACKEND=metal is set; Simulator uses GGUF (BLAS) since Simulator has no ANE.
if [ "$kind" = "device" ] && [ "${JAK_IOS_BACKEND:-ane}" = "ane" ] && [ -d "$data_dir/qwen3_5_0_8b_ane/chunk_a.mlmodelc" ]; then
  cp -R "$data_dir/qwen3_5_0_8b_ane" "$app/qwen3_5_0_8b_ane"
elif [ -f "$data_dir/tj-qwen35-0.8b-Q4_K_M.gguf" ]; then
  cp "$data_dir/tj-qwen35-0.8b-Q4_K_M.gguf" "$app/tj-qwen35-0.8b-Q4_K_M.gguf"
fi

fonts_dir="${IOS_FONTS:-$HOME/ios-holo-fonts}"
if [ -d "$fonts_dir" ]; then
  mkdir -p "$app/fonts"
  cp "$fonts_dir"/*.ttf "$fonts_dir"/*.otf "$app/fonts/" 2>/dev/null || true
fi

if xcrun --find actool >/dev/null 2>&1 && [ -d "$root/assets/Assets.xcassets" ]; then
  xcrun actool "$root/assets/Assets.xcassets" \
    --compile "$app" \
    --platform "$sdk_platform" \
    --minimum-deployment-target "$min" \
    --app-icon AppIcon \
    --output-partial-info-plist "$app/.icon-partial.plist" >/dev/null
  rm -f "$app/.icon-partial.plist"
elif [ -d "$root/assets/ios-icons" ]; then
  cp "$root/assets/ios-icons"/*.png "$app/" 2>/dev/null || true
fi

cat > "$app/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>jak-ios</string>
<key>CFBundleIdentifier</key><string>$id</string>
<key>CFBundleName</key><string>JakOffline</string>
<key>CFBundleDisplayName</key><string>JakOffline</string>
<key>CFBundleIcons</key><dict>
<key>CFBundlePrimaryIcon</key><dict>
<key>CFBundleIconFiles</key><array><string>AppIcon60x60</string></array>
<key>CFBundleIconName</key><string>AppIcon</string>
</dict>
</dict>
<key>CFBundleIcons~ipad</key><dict>
<key>CFBundlePrimaryIcon</key><dict>
<key>CFBundleIconFiles</key><array><string>AppIcon60x60</string><string>AppIcon76x76</string></array>
<key>CFBundleIconName</key><string>AppIcon</string>
</dict>
</dict>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>0.3.12</string>
<key>CFBundleVersion</key><string>17</string>
<key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
<key>CFBundleSupportedPlatforms</key><array><string>$platform</string></array>
<key>MinimumOSVersion</key><string>$min</string>
<key>UIDeviceFamily</key><array><integer>1</integer><integer>2</integer></array>
<key>UIRequiredDeviceCapabilities</key><array><string>arm64</string></array>
<key>UILaunchScreen</key><dict/>
<key>UISupportedInterfaceOrientations</key><array><string>UIInterfaceOrientationPortrait</string><string>UIInterfaceOrientationLandscapeLeft</string><string>UIInterfaceOrientationLandscapeRight</string></array>
<key>UIStatusBarStyle</key><string>UIStatusBarStyleLightContent</string>
<key>CADisableMinimumFrameDurationOnPhone</key><true/>
<key>NSLocationWhenInUseUsageDescription</key><string>Find the nearest TransJakarta, MRT, LRT, or KRL stop completely offline using GPS.</string>
<key>UIApplicationSceneManifest</key><dict>
<key>UIApplicationSupportsMultipleScenes</key><false/>
<key>UISceneConfigurations</key><dict>
<key>UIWindowSceneSessionRoleApplication</key><array><dict>
<key>UISceneConfigurationName</key><string>Default</string>
<key>UISceneDelegateClassName</key><string>JakSceneDelegate</string>
</dict></array>
</dict>
</dict>
</dict></plist>
PLIST

plutil -lint "$app/Info.plist" >/dev/null
xattr -cr "$app" 2>/dev/null || true
codesign --force --sign "${APPLE_SIGN_IDENTITY:--}" "$app"
echo "Built iOS app bundle: $app"
ls -lh "$app"
