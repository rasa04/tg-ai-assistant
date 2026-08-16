// Окно на маке. Бэкенд стартует здесь же, в этом процессе, и умирает вместе с
// приложением — никакого launchd и никакого автозапуска в фоне.
//
// Страница грузится не с file://, а с http://127.0.0.1:PORT, которую отдаёт тот
// же бэкенд: тогда origin у неё нормальный, запросы к API same-origin, и весь
// вопрос с CORS и preload-мостом отпадает.
const { app, BrowserWindow, shell } = require('electron');

let win;
let backend;

app.setName('Claude Sessions');
app.enableSandbox();

async function createWindow() {
  const { start } = await import('../server/server.mjs');
  backend = backend || start();
  win = new BrowserWindow({
    title: 'Claude Sessions',
    width: 900,
    height: 720,
    minWidth: 480,
    minHeight: 420,
    backgroundColor: '#17181c',
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      devTools: !app.isPackaged,
      webSecurity: true,
    },
  });
  win.webContents.setWindowOpenHandler(({ url }) => {
    if (url.startsWith('https:')) void shell.openExternal(url);
    return { action: 'deny' };
  });
  win.webContents.on('will-navigate', (event, url) => {
    if (!url.startsWith(backend.url())) event.preventDefault();
  });
  win.on('closed', () => {
    win = undefined;
  });
  // Токен окно берёт из своего же процесса, а не по HTTP: раздавать его без
  // токена было бы дырой размером со всё остальное.
  await win.loadURL(`${backend.url()}/#t=${encodeURIComponent(backend.token)}`);
}

if (!app.requestSingleInstanceLock()) {
  app.quit();
} else {
  app.on('second-instance', () => {
    if (!win) return;
    if (win.isMinimized()) win.restore();
    win.focus();
  });
  app.whenReady().then(createWindow);
  app.on('activate', () => {
    if (!win) void createWindow();
  });
  app.on('window-all-closed', () => app.quit());
  app.on('will-quit', () => backend?.stop());
}
