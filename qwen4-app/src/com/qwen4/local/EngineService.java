package com.qwen4.local;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.os.Binder;
import android.os.Build;
import android.os.IBinder;
import android.os.Parcel;
import android.os.PowerManager;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Isolated :engine foreground service hosting bare-metal Hexagon v81 HMX via Direct JNI + Android Binder IPC.
 * Zero HTTP server, zero TCP loopback ports, instant 8+ GB kernel RAM reclaim on Stop!
 */
public class EngineService extends Service {
    public static final String ACTION_START  = "com.qwen4.local.ACTION_START";
    public static final String ACTION_SWITCH = "com.qwen4.local.ACTION_SWITCH";
    public static final String ACTION_STOP   = "com.qwen4.local.ACTION_STOP";

    public static final String EXTRA_PRESET     = "preset";
    public static final String EXTRA_PORT       = "port";
    public static final String EXTRA_NDRAFT     = "ndraft";
    public static final String EXTRA_MODEL_PATH = "model_path";

    public static final String MODELS_DIR = "/sdcard/Models/Qwen4";
    public static final String MODEL_HEX  = "/sdcard/Models/Qwen4/Qwen4-35B-A3B-Heretic-v3-HMX.q4hex";
    public static final String MODEL_PLE = "/sdcard/Models/Qwen4/Qwen4-35B-A3B-Full40-HMX-Compact-00002-of-00002.gguf";
    public static final String MODEL_DF2 = "/sdcard/Models/Qwen4/Qwen4-35B-A3B-Dflash2-HMX.q4df2";

    // Engine lifecycle states
    public static final int STATE_IDLE    = 0;
    public static final int STATE_LOADING = 1;
    public static final int STATE_READY   = 2;
    public static final int STATE_ERROR   = 3;

    // Binder transaction codes (MainActivity -> EngineService)
    public static final String IPC_DESC    = "com.qwen4.local.IEngine";
    public static final int TX_GET_STATUS  = Binder.FIRST_CALL_TRANSACTION + 1;
    public static final int TX_GENERATE    = Binder.FIRST_CALL_TRANSACTION + 2;
    public static final int TX_ABORT       = Binder.FIRST_CALL_TRANSACTION + 3;

    // Callback transaction codes (EngineService -> MainActivity)
    public static final String CB_DESC     = "com.qwen4.local.IGenCallback";
    public static final int CB_DELTA       = Binder.FIRST_CALL_TRANSACTION + 10;
    public static final int CB_TIMINGS     = Binder.FIRST_CALL_TRANSACTION + 11;
    public static final int CB_DONE        = Binder.FIRST_CALL_TRANSACTION + 12;
    public static final int CB_ERROR       = Binder.FIRST_CALL_TRANSACTION + 13;
    public static final int CB_PREFILL     = Binder.FIRST_CALL_TRANSACTION + 14;

    private static final String CHANNEL_ID = "qwen4_engine_ch";
    private static final int NOTIF_ID = 1001;

    static {
        System.loadLibrary("qwen4_jni");
    }

    public static native int nativeLoadEngine(
            String q4hexPath, String plePath, String df2Path,
            String libDir, String logPath, int nDraft);

    public static native void nativeUnloadEngine();
    public static native void nativeAbortGeneration();

    public static native int nativeGenerate(
            byte[][] roles, byte[][] contents,
            float temp, float topP, int topK, float minP,
            float presencePenalty, float frequencyPenalty,
            float repeatPenalty, float dryMultiplier,
            int maxToks, int reasoningBudget,
            NativeGenCallback callback);

    public interface NativeGenCallback {
        void onPrefill(int done, int total, double elapsedMs, double ppS);
        void onDeltaBytes(byte[] utf8);
        void onTimings(double tps, double prefillTps, int predN, int reasoningToks, int stopFlags);
    }

    private PowerManager.WakeLock wakeLock;
    private volatile int state = STATE_IDLE;
    private volatile String activePreset = "heretic_df2";
    private volatile String activeModelPath = MODEL_HEX;
    private volatile boolean stopping = false;
    private volatile long opGen = 0L;
    private final ExecutorService workerExec = Executors.newSingleThreadExecutor();

    private final Binder binder = new Binder() {
        @Override
        protected boolean onTransact(int code, Parcel data, Parcel reply, int flags) {
            if (code == TX_GET_STATUS) {
                data.enforceInterface(IPC_DESC);
                reply.writeNoException();
                reply.writeInt(state);
                reply.writeString(activePreset);
                reply.writeString(activeModelPath);
                return true;
            }
            if (code == TX_ABORT) {
                data.enforceInterface(IPC_DESC);
                nativeAbortGeneration();
                reply.writeNoException();
                return true;
            }
            if (code == TX_GENERATE) {
                data.enforceInterface(IPC_DESC);
                int n = data.readInt();
                final byte[][] roles = new byte[n][];
                final byte[][] contents = new byte[n][];
                for (int i = 0; i < n; i++) {
                    roles[i] = data.createByteArray();
                    contents[i] = data.createByteArray();
                }
                final float temp = data.readFloat();
                final float topP = data.readFloat();
                final int topK = data.readInt();
                final float minP = data.readFloat();
                final float presPen = data.readFloat();
                final float freqPen = data.readFloat();
                final float repPen = data.readFloat();
                final float dryMult = data.readFloat();
                final int maxToks = data.readInt();
                final int budget = data.readInt();
                final IBinder cb = data.readStrongBinder();
                reply.writeNoException();

                new Thread(() -> runNativeGen(roles, contents, temp, topP, topK, minP, presPen, freqPen, repPen, dryMult, maxToks, budget, cb),
                        "Qwen4GenWorker").start();
                return true;
            }
            return false;
        }
    };

    private void runNativeGen(byte[][] roles, byte[][] contents,
                              float temp, float topP, int topK, float minP,
                              float presPen, float freqPen, float repPen, float dryMult,
                              int maxToks, int budget, final IBinder cb) {
        if (state != STATE_READY) {
            sendError(cb, "引擎未就绪");
            return;
        }
        try {
            int rc = nativeGenerate(roles, contents, temp, topP, topK, minP, presPen, freqPen, repPen, dryMult, maxToks, budget,
                    new NativeGenCallback() {
                        @Override
                        public void onPrefill(int done, int total, double elapsedMs, double ppS) {
                            if (cb == null) return;
                            Parcel p = Parcel.obtain();
                            try {
                                p.writeInterfaceToken(CB_DESC);
                                p.writeInt(done);
                                p.writeInt(total);
                                p.writeDouble(elapsedMs);
                                p.writeDouble(ppS);
                                cb.transact(CB_PREFILL, p, null, IBinder.FLAG_ONEWAY);
                            } catch (Throwable t) {
                                nativeAbortGeneration();
                            } finally {
                                p.recycle();
                            }
                        }

                        @Override
                        public void onDeltaBytes(byte[] utf8) {
                            if (cb == null || utf8 == null || utf8.length == 0) return;
                            Parcel p = Parcel.obtain();
                            try {
                                p.writeInterfaceToken(CB_DESC);
                                p.writeByteArray(utf8);
                                cb.transact(CB_DELTA, p, null, IBinder.FLAG_ONEWAY);
                            } catch (Throwable t) {
                                nativeAbortGeneration();
                            } finally {
                                p.recycle();
                            }
                        }

                        @Override
                        public void onTimings(double tps, double prefillTps, int predN, int rToks, int stopFlags) {
                            if (cb == null) return;
                            Parcel p = Parcel.obtain();
                            Parcel r = Parcel.obtain();
                            try {
                                p.writeInterfaceToken(CB_DESC);
                                p.writeDouble(tps);
                                p.writeDouble(prefillTps);
                                p.writeInt(predN);
                                p.writeInt(rToks);
                                p.writeInt(stopFlags);
                                // Synchronous (flags=0) so CB_TIMINGS strictly happens-before CB_DONE!
                                cb.transact(CB_TIMINGS, p, r, 0);
                            } catch (Throwable ignored) {
                            } finally {
                                p.recycle();
                                r.recycle();
                            }
                        }
                    });
            if (rc == 0) {
                sendDone(cb);
            } else {
                sendError(cb, "推理错误 rc=" + rc);
            }
        } catch (Throwable t) {
            sendError(cb, t.getMessage() != null ? t.getMessage() : "JNI 异常");
        }
    }

    private void sendDone(IBinder cb) {
        if (cb == null) return;
        Parcel p = Parcel.obtain();
        Parcel r = Parcel.obtain();
        try {
            p.writeInterfaceToken(CB_DESC);
            // Synchronous (flags=0) so CB_DONE strictly orders after CB_TIMINGS!
            cb.transact(CB_DONE, p, r, 0);
        } catch (Throwable ignored) {
        } finally {
            p.recycle();
            r.recycle();
        }
    }

    private void sendError(IBinder cb, String msg) {
        if (cb == null) return;
        Parcel p = Parcel.obtain();
        try {
            p.writeInterfaceToken(CB_DESC);
            p.writeByteArray((msg != null ? msg : "error").getBytes(StandardCharsets.UTF_8));
            cb.transact(CB_ERROR, p, null, IBinder.FLAG_ONEWAY);
        } catch (Throwable ignored) {
        } finally {
            p.recycle();
        }
    }

    @Override
    public void onCreate() {
        super.onCreate();
        createChannel();
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        if (intent == null) {
            stopSelf();
            return START_NOT_STICKY;
        }
        String action = intent.getAction();
        if (ACTION_STOP.equals(action)) {
            opGen++;
            stopping = true;
            state = STATE_IDLE;
            nativeAbortGeneration();
            workerExec.execute(this::stopEngineCleanly);
            return START_NOT_STICKY;
        }
        boolean isStart  = ACTION_START.equals(action);
        boolean isSwitch = ACTION_SWITCH.equals(action);
        if (!isStart && !isSwitch) {
            stopSelf();
            return START_NOT_STICKY;
        }

        String preset = intent.hasExtra(EXTRA_PRESET) ? intent.getStringExtra(EXTRA_PRESET) : "heretic_df2";
        int defaultDraft = "heretic_pure".equals(preset) ? 0 : -1;
        int nDraft = intent.getIntExtra(EXTRA_NDRAFT, defaultDraft);
        String reqModel = intent.hasExtra(EXTRA_MODEL_PATH) ? intent.getStringExtra(EXTRA_MODEL_PATH) : null;
        if (reqModel == null || reqModel.trim().isEmpty()) reqModel = MODEL_HEX;

        boolean busy = (state == STATE_LOADING || state == STATE_READY);
        boolean sameConfig = reqModel.equals(activeModelPath) && preset.equals(activePreset);
        if (isStart && busy && sameConfig) {
            return START_NOT_STICKY;
        }

        final long myGen = ++opGen;
        activePreset = preset;
        activeModelPath = reqModel;
        final String finalModelPath = reqModel;

        Notification n = buildNotification(preset, finalModelPath);
        if (Build.VERSION.SDK_INT >= 34) {
            startForeground(NOTIF_ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE);
        } else {
            startForeground(NOTIF_ID, n);
        }

        state = STATE_LOADING;
        stopping = false;
        if (busy) {
            nativeAbortGeneration();
        }

        PowerManager pm = (PowerManager) getSystemService(POWER_SERVICE);
        if (pm != null && (wakeLock == null || !wakeLock.isHeld())) {
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "Qwen4Chat::EngineLock");
            wakeLock.acquire();
        }

        final boolean useDf2 = (nDraft != 0) && new File(MODEL_DF2).exists();
        final String finalDf2 = useDf2 ? MODEL_DF2 : "";
        final int finalDraft = useDf2 ? nDraft : 0;

        workerExec.execute(() -> {
            if (stopping || myGen != opGen) return;
            try {
                nativeAbortGeneration();
                nativeUnloadEngine();
                Thread.sleep(200);
            } catch (Throwable ignored) {}
            if (stopping || myGen != opGen) return;
            String libDir = getApplicationInfo().nativeLibraryDir;
            File logDir = getExternalFilesDir(null);
            File logFile = new File(logDir != null ? logDir : getFilesDir(), "engine.log");
            int rc = nativeLoadEngine(finalModelPath, MODEL_PLE, finalDf2, libDir, logFile.getAbsolutePath(), finalDraft);
            if (rc == 0 && !stopping && myGen == opGen) {
                state = STATE_READY;
            } else if (myGen == opGen) {
                state = stopping ? STATE_IDLE : STATE_ERROR;
                releaseAndStopService();
            }
        });

        return START_NOT_STICKY;
    }

    private void stopEngineCleanly() {
        stopping = true;
        state = STATE_IDLE;
        try {
            nativeAbortGeneration();
            nativeUnloadEngine();
        } catch (Throwable ignored) {}
        releaseAndStopService();
    }

    private void releaseAndStopService() {
        state = STATE_IDLE;
        try {
            if (wakeLock != null && wakeLock.isHeld()) wakeLock.release();
        } catch (Throwable ignored) {}
        try {
            stopForeground(STOP_FOREGROUND_REMOVE);
        } catch (Throwable ignored) {}
        stopSelf();
    }

    @Override
    public void onDestroy() {
        super.onDestroy();
        opGen++;
        stopping = true;
        workerExec.shutdownNow();
        try {
            nativeAbortGeneration();
            nativeUnloadEngine();
            if (wakeLock != null && wakeLock.isHeld()) wakeLock.release();
        } catch (Throwable ignored) {}
        new Thread(() -> {
            try { Thread.sleep(150); } catch (InterruptedException ignored) {}
            android.os.Process.killProcess(android.os.Process.myPid());
        }, "Qwen4ExitThread").start();
    }

    private void createChannel() {
        NotificationManager nm = (NotificationManager) getSystemService(NOTIFICATION_SERVICE);
        if (nm != null) {
            NotificationChannel ch = new NotificationChannel(CHANNEL_ID, "Qwen4 Engine", NotificationManager.IMPORTANCE_LOW);
            nm.createNotificationChannel(ch);
        }
    }

    public static String shortModelLabel(String path) {
        if (path == null) return "Qwen4";
        String low = path.toLowerCase(java.util.Locale.US);
        if (low.contains("official")) return "官方原版";
        if (low.contains("huihui"))   return "Huihui";
        if (low.contains("heretic"))  return "Heretic-v3";
        int sl = path.lastIndexOf('/');
        return (sl >= 0 && sl + 1 < path.length()) ? path.substring(sl + 1) : path;
    }

    private Notification buildNotification(String preset, String modelPath) {
        Intent openIntent = new Intent(this, MainActivity.class);
        openIntent.putExtra("autostart", false);
        PendingIntent openPi = PendingIntent.getActivity(this, 0, openIntent,
                PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);

        Intent stopIntent = new Intent(this, EngineService.class);
        stopIntent.setAction(ACTION_STOP);
        PendingIntent stopPi = PendingIntent.getService(this, 1, stopIntent,
                PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);

        String modeLabel = "heretic_pure".equals(preset) ? "HMX 纯净" : "HMX + DFlash-2";
        String modelTag = shortModelLabel(modelPath);
        return new Notification.Builder(this, CHANNEL_ID)
                .setContentTitle("Qwen4 本地引擎 · " + modelTag)
                .setContentText("Hexagon v81 · " + modeLabel + " · 直连无网络")
                .setSmallIcon(android.R.drawable.ic_media_play)
                .setContentIntent(openPi)
                .addAction(new Notification.Action.Builder(null, "停止并释放内存", stopPi).build())
                .setOngoing(true)
                .build();
    }

    @Override
    public IBinder onBind(Intent intent) {
        return binder;
    }
}
