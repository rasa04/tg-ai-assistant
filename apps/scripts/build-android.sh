#!/usr/bin/env bash
# Собирает debug-APK. Release не делаем: без ключа подписи он всё равно не ставится,
# а debug ставится и работает.
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
tooling="~/lab/money_manager/.tooling"

export JAVA_HOME="${JAVA_HOME:-$tooling/jdk/Contents/Home}"
export ANDROID_HOME="${ANDROID_HOME:-$tooling/android-sdk}"

cd "$project_dir"
npm run build
# Каталог android/ генерится один раз и коммитится; правки поверх — идемпотентны.
[ -d android ] || npx cap add android
node scripts/patch-android.mjs
npx cap sync android

cd android
./gradlew assembleDebug
echo "APK: $project_dir/android/app/build/outputs/apk/debug/app-debug.apk"
