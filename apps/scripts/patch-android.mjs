// Правки, которые нужны поверх того, что генерит `cap add android`.
// Идемпотентно: гоняется на каждой сборке, второй раз ничего не делает.
import fs from 'node:fs';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..', 'android');
const edit = (file, apply) => {
  const full = path.join(root, file);
  const before = fs.readFileSync(full, 'utf8');
  const after = apply(before);
  if (after !== before) {
    fs.writeFileSync(full, after);
    console.log(`patched ${file}`);
  }
};

edit('gradle.properties', (t) =>
  // Дефолтных 1536m R8 не хватает и он падает в OOM. Debug это не трогает,
  // но release-сборка без этого не проходит.
  t.includes('Xmx4g') ? t : `${t.trimEnd()}\norg.gradle.jvmargs=-Xmx4g -XX:MaxMetaspaceSize=1g\norg.gradle.caching=true\n`,
);

edit('variables.gradle', (t) =>
  // targetSdk 35 = принудительный edge-to-edge: окно перестаёт ужиматься под
  // клавиатуру, и поле ввода внизу экрана уходит под неё. Лечится либо
  // разбором insets в MainActivity, либо одной цифрой здесь. Сайдлоад в Play не
  // выкладывают, требование Google про 35 нас не касается.
  t.replace(/targetSdkVersion\s*=\s*35/, 'targetSdkVersion = 34'),
);

edit('app/src/main/AndroidManifest.xml', (t) => {
  let out = t;
  // Ходим на мак по открытому http в локалке — иначе система рвёт соединение.
  out = out.includes('usesCleartextTraffic')
    ? out.replace(/android:usesCleartextTraffic="false"/, 'android:usesCleartextTraffic="true"')
    : out.replace(/<application\s/, '<application\n        android:usesCleartextTraffic="true"\n        ');
  // Токен лежит в localStorage WebView — из авто-бэкапа его вынимают adb-шелом.
  out = out.includes('android:allowBackup')
    ? out.replace(/android:allowBackup="true"/, 'android:allowBackup="false"')
    : out.replace(/<application\s/, '<application\n        android:allowBackup="false"\n        ');
  // Без явного режима система панорамирует окно вместо пересбора, и клавиатура
  // ложится поверх поля ввода.
  if (!out.includes('windowSoftInputMode')) {
    out = out.replace(/(<activity\s)/, '$1\n            android:windowSoftInputMode="adjustResize"');
  }
  return out;
});
