#!/usr/bin/env bash
# Builds CineMood.apk without Gradle: aapt -> javac -> dx -> aapt add -> zipalign -> apksigner
set -euo pipefail
cd "$(dirname "$0")"
SDK=/usr/lib/android-sdk
JAR=$SDK/platforms/android-23/android.jar
BT=$SDK/build-tools/debian
rm -rf build && mkdir -p build/gen build/obj build/apk
aapt package -f -m -J build/gen -M AndroidManifest.xml -S res -I "$JAR"
javac --release 8 -nowarn -d build/obj -classpath "$JAR" -sourcepath "src:build/gen" \
  src/com/cinemood/app/*.java build/gen/com/cinemood/app/R.java 2>&1 | grep -v "warning" || true
"$BT/dx" --dex --output=build/apk/classes.dex build/obj
aapt package -f -M AndroidManifest.xml -S res -A assets -I "$JAR" -F build/unsigned.apk build/apk
zipalign -f -p 4 build/unsigned.apk build/aligned.apk
[ -f cinemood.keystore ] || keytool -genkeypair -keystore cinemood.keystore -alias cinemood -keyalg RSA -keysize 2048 \
  -validity 10000 -storepass cinemood -keypass cinemood -dname "CN=CineMood, O=Personal, C=TR" >/dev/null 2>&1
apksigner sign --ks cinemood.keystore --ks-pass pass:cinemood --key-pass pass:cinemood --out CineMood.apk build/aligned.apk
apksigner verify --print-certs CineMood.apk | head -3
ls -la CineMood.apk
