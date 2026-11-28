/**
 * ExamGuard - Native Desktop Electron Application
 * Bundles Python FastAPI AI Engine + Modern Dark Dashboard
 * Features:
 *   - Automatic Python backend lifecycle management (start/stop)
 *   - Native frameless/dark window shell
 *   - Auto-updates via GitHub Releases with confirmation prompt
 */

const { app, BrowserWindow, dialog, Notification } = require('electron');
const fs = require('fs');
const path = require('path');
const http = require('http');
const { spawn } = require('child_process');
const { autoUpdater } = require('electron-updater');

let mainWindow = null;
let pythonProcess = null;
let isQuitting = false;
let backendStartError = null;
let backendExitedEarly = false;
let recentStderr = [];

const BACKEND_PORT = 8000;
const BACKEND_URL = `http://127.0.0.1:${BACKEND_PORT}`;

// Configure Auto-Updater
autoUpdater.autoDownload = false;
autoUpdater.autoInstallOnAppQuit = true;

/**
 * Resolves the backend launch target (bundled standalone binary in packaged builds,
 * or local Python + run.py in development mode).
 */
function getBackendLaunchConfig() {
    if (app.isPackaged) {
        const exeName = process.platform === 'win32' ? 'examguard-backend.exe' : 'examguard-backend';
        const backendDir = path.join(process.resourcesPath, 'backend');
        const bundledExe = path.join(backendDir, exeName);
        return {
            command: bundledExe,
            args: ['--no-browser'],
            cwd: backendDir,
            isBundled: true
        };
    }

    const rootDir = path.join(__dirname, '..');
    const venvPython = path.join(rootDir, 'venv', 'bin', 'python');
    const venvWindows = path.join(rootDir, 'venv', 'Scripts', 'python.exe');

    let pythonExe = process.platform === 'win32' ? 'python' : 'python3';
    if (fs.existsSync(venvPython)) {
        pythonExe = venvPython;
    } else if (fs.existsSync(venvWindows)) {
        pythonExe = venvWindows;
    }

    return {
        command: pythonExe,
        args: [path.join(rootDir, 'run.py'), '--no-browser'],
        cwd: rootDir,
        isBundled: false
    };
}

/**
 * Spawns the ExamGuard AI backend as a background child process.
 */
function startPythonBackend() {
    const launch = getBackendLaunchConfig();
    backendStartError = null;
    backendExitedEarly = false;
    recentStderr = [];

    console.log(`[ExamGuard Desktop] Spawning backend via: ${launch.command}`);
    console.log(`[ExamGuard Desktop] Args: ${launch.args.join(' ')}`);

    if (launch.isBundled && !fs.existsSync(launch.command)) {
        backendStartError = `Bundled AI backend executable was not found at:\n${launch.command}`;
        console.error(`[ExamGuard Desktop] ${backendStartError}`);
        return;
    }

    const env = {
        ...process.env,
        PYTHONUNBUFFERED: '1',
        EXAMGUARD_HOST: '127.0.0.1',
        EXAMGUARD_PORT: String(BACKEND_PORT)
    };

    if (app.isPackaged) {
        env.EXAMGUARD_DATA_DIR = app.getPath('userData');
    }

    pythonProcess = spawn(launch.command, launch.args, {
        cwd: launch.cwd,
        env,
        windowsHide: true,
        stdio: ['ignore', 'pipe', 'pipe']
    });

    pythonProcess.on('error', (err) => {
        console.error('[ExamGuard Desktop] Failed to spawn backend process:', err);
        backendStartError = launch.isBundled
            ? `Failed to start bundled AI backend (${err.code || err.message}).`
            : `Failed to start Python backend (${err.code || err.message}). Ensure Python and dependencies are installed for dev mode.`;
        pythonProcess = null;
    });

    pythonProcess.stdout.on('data', (data) => {
        const text = data.toString().trim();
        if (text) console.log(`[Backend] ${text}`);
    });

    pythonProcess.stderr.on('data', (data) => {
        const text = data.toString().trim();
        if (text) {
            console.error(`[Backend Err] ${text}`);
            recentStderr.push(text);
            if (recentStderr.length > 20) recentStderr.shift();
        }
    });

    pythonProcess.on('close', (code) => {
        console.log(`[ExamGuard Desktop] Backend exited with code ${code}`);
        if (!isQuitting) {
            backendExitedEarly = true;
            if (!backendStartError && code !== 0) {
                backendStartError = `Backend process exited unexpectedly with code ${code}.`;
            }
        }
        pythonProcess = null;
    });
}

/**
 * Polls the Python backend until it responds 200 OK.
 */
function waitForBackend(callback, retries = 90) {
    if (backendStartError || backendExitedEarly) {
        const stderrDetails = recentStderr.length > 0
            ? `\n\nDetails:\n${recentStderr.slice(-6).join('\n')}`
            : '';
        dialog.showErrorBox(
            'Backend Startup Error',
            `${backendStartError || 'The ExamGuard AI engine stopped before becoming ready.'}${stderrDetails}`
        );
        app.quit();
        return;
    }

    if (retries <= 0) {
        dialog.showErrorBox(
            'Backend Startup Error',
            'Timed out waiting for the ExamGuard AI engine to start.'
        );
        cleanupPythonBackend();
        app.quit();
        return;
    }

    http.get(`${BACKEND_URL}/api/status`, (res) => {
        if (res.statusCode === 200) {
            console.log('[ExamGuard Desktop] Backend is ready!');
            callback();
        } else {
            setTimeout(() => waitForBackend(callback, retries - 1), 500);
        }
    }).on('error', () => {
        setTimeout(() => waitForBackend(callback, retries - 1), 500);
    });
}

/**
 * Creates the primary application window.
 */
function createMainWindow() {
    mainWindow = new BrowserWindow({
        width: 1440,
        height: 920,
        minWidth: 1080,
        minHeight: 700,
        backgroundColor: '#050505',
        title: 'ExamGuard - AI Exam Environment Monitoring System',
        webPreferences: {
            nodeIntegration: false,
            contextIsolation: true
        }
    });

    // Remove standard top menu bar for clean modern look
    mainWindow.setMenuBarVisibility(false);

    // Load the dashboard
    mainWindow.loadURL(BACKEND_URL);

    mainWindow.on('closed', () => {
        mainWindow = null;
    });
}

/**
 * Checks for GitHub updates and shows interactive prompt dialogs.
 */
function setupAutoUpdater() {
    // Only check updates in packaged app to avoid dev errors
    if (!app.isPackaged) {
        console.log('[AutoUpdater] Development mode: skipping GitHub release check.');
        return;
    }

    autoUpdater.on('checking-for-update', () => {
        console.log('[AutoUpdater] Checking for updates on GitHub...');
    });

    autoUpdater.on('update-available', (info) => {
        console.log('[AutoUpdater] Update available:', info.version);
        dialog.showMessageBox(mainWindow, {
            type: 'info',
            title: 'ExamGuard Update Available',
            message: `A new version of ExamGuard (v${info.version}) is available.`,
            detail: `Would you like to download and install this update now?\n\nRelease Notes:\n${info.releaseNotes || 'General improvements and detection updates.'}`,
            buttons: ['Download Update', 'Remind Me Later'],
            defaultId: 0,
            cancelId: 1
        }).then((result) => {
            if (result.response === 0) {
                autoUpdater.downloadUpdate();
                if (Notification.isSupported()) {
                    new Notification({
                        title: 'ExamGuard Update',
                        body: 'Downloading update in the background...'
                    }).show();
                }
            }
        });
    });

    autoUpdater.on('update-not-available', () => {
        console.log('[AutoUpdater] App is up to date.');
    });

    autoUpdater.on('download-progress', (progressObj) => {
        console.log(`[AutoUpdater] Download speed: ${progressObj.bytesPerSecond} - Downloaded ${progressObj.percent.toFixed(1)}%`);
    });

    autoUpdater.on('update-downloaded', (info) => {
        console.log('[AutoUpdater] Update downloaded.');
        dialog.showMessageBox(mainWindow, {
            type: 'question',
            title: 'Update Ready to Install',
            message: `ExamGuard v${info.version} has been downloaded.`,
            detail: 'Restart ExamGuard now to apply the update?',
            buttons: ['Restart Now', 'Later'],
            defaultId: 0,
            cancelId: 1
        }).then((result) => {
            if (result.response === 0) {
                autoUpdater.quitAndInstall();
            }
        });
    });

    autoUpdater.on('error', (err) => {
        console.warn('[AutoUpdater] Update check error:', err.message);
    });

    // Check on startup
    autoUpdater.checkForUpdates();
}

/**
 * Gracefully shuts down the Python backend child process.
 */
function cleanupPythonBackend() {
    isQuitting = true;
    const proc = pythonProcess;
    pythonProcess = null;
    if (proc) {
        console.log('[ExamGuard Desktop] Terminating Python backend...');
        try {
            if (process.platform === 'win32') {
                if (proc.pid) {
                    spawn('taskkill', ['/pid', String(proc.pid), '/f', '/t'], { windowsHide: true });
                }
            } else {
                proc.kill('SIGINT');
                // Force kill if not dead after 2s
                setTimeout(() => {
                    try {
                        if (!proc.killed) proc.kill('SIGKILL');
                    } catch (_) {}
                }, 2000);
            }
        } catch (e) {
            console.error('[ExamGuard Desktop] Error killing Python process:', e);
        }
    }
}

// App Lifecycle
app.whenReady().then(() => {
    startPythonBackend();

    waitForBackend(() => {
        createMainWindow();
        setupAutoUpdater();
    });

    app.on('activate', () => {
        if (BrowserWindow.getAllWindows().length === 0) {
            createMainWindow();
        }
    });
});

app.on('window-all-closed', () => {
    cleanupPythonBackend();
    if (process.platform !== 'darwin') {
        app.quit();
    }
});

app.on('before-quit', () => {
    cleanupPythonBackend();
});

