package com.qwen4.local;

import android.app.Activity;
import android.app.ActivityManager;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.ComponentName;
import android.content.Intent;
import android.content.ServiceConnection;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.content.res.ColorStateList;
import android.content.res.Configuration;
import android.graphics.Color;
import android.graphics.Rect;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Binder;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.Parcel;
import android.provider.Settings;
import android.text.Editable;
import android.text.InputType;
import android.text.TextUtils;
import android.text.TextWatcher;
import android.view.Choreographer;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.VelocityTracker;
import android.view.View;
import android.view.ViewConfiguration;
import android.view.ViewGroup;
import android.view.Window;
import android.view.WindowInsetsController;
import android.view.WindowManager;
import android.view.animation.PathInterpolator;
import android.view.inputmethod.InputMethodManager;
import android.webkit.JsResult;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.HorizontalScrollView;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.TextView;
import android.widget.Toast;

import java.io.BufferedReader;
import java.io.ByteArrayInputStream;
import java.io.File;
import java.io.FileReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * 100% Native Android Qwen4Chat UI (ZERO WebView, ZERO HTTP server, ZERO INTERNET permission!).
 * Direct JNI + Android Binder IPC to isolated :engine process -> lowest possible RAM & latency.
 */
public class MainActivity extends Activity {
    private static final String PREFS_NAME      = "qwen4_app_prefs";
    private static final String PREF_PRESET     = "selected_preset";
    private static final String PREF_MODEL_PATH = "selected_model_path";

    private static final String[] PRESET_TITLES = {"HMX + DFlash-2", "纯 HMX B=1"};
    private static final String[] PRESET_SUBS   = {
            "自适应投机加速 (2~7 tok) · 推荐",
            "纯净逐 Token 解码 · 省 136 MB 内存"
    };
    private static final String[] PRESET_KEYS = {"heretic_df2", "heretic_pure"};

    private static final String[] STARTER_LABELS = {
            "编写并发安全的 Python LRU 缓存",
            "推理：3 台机器 3 分钟产 3 个零件…",
            "用表格对比 TCP、UDP 与 QUIC"
    };
    private static final String[] STARTER_PROMPTS = {
            "请用 Python 编写一个线程安全的 LRU 缓存类，包含代码注释和时间复杂度分析。",
            "逻辑推理：3 台机器 3 分钟能生产 3 个零件，那么 100 台机器生产 100 个零件需要多少分钟？请简洁清晰地说明原因。",
            "请用 Markdown 表格对比 TCP、UDP 与 QUIC 在延迟、可靠性和适用场景上的核心差异。"
    };

    private ChatStore store;
    private ThemePalette pal;

    // Top bar
    private View topStatusDot;
    private TextView topModelLabel;
    private TextView permBanner;

    // Main area
    private FrameLayout centerContainer;
    private ScrollView welcomeScroll;
    private TextView welcomeCtaBtn;
    private TextView welcomeSubHint;
    private ScrollView chatScroll;
    private LinearLayout chatFeed;

    // Floating capsule composer
    private LinearLayout composerWrap;
    private EditText inputEdit;
    private LinearLayout thinkChip;
    private ImageView thinkChipIcon;
    private TextView thinkChipText;
    private View sysActiveDot;
    private FrameLayout sendBtn;
    private ImageView sendBtnIcon;

    // Flagship iOS / Material 3 cubic Bezier curves (responsive start, silky settle; NO sluggish AccelerateInterpolator!)
    private static final PathInterpolator CURVE_ENTER = new PathInterpolator(0.20f, 0.90f, 0.25f, 1.00f);
    private static final PathInterpolator CURVE_EXIT  = new PathInterpolator(0.32f, 0.72f, 0.00f, 1.00f);

    // In-window sliding left history drawer (120Hz velocity-inheriting spring + Bezier)
    private View drawerScrim;
    private SwipeableDrawerLayout drawerPanel;
    private int drawerWidthPx;
    private boolean drawerOpen = false;
    private final PanelPhysics drawerPhysics = new PanelPhysics();

    // In-window symmetric bottom sheet overlay (120Hz velocity-inheriting spring + Bezier)
    private View bottomScrim;
    private SwipeableBottomSheetLayout bottomSheetHost;
    private FrameLayout bottomContentSlot;
    private boolean bottomSheetOpen = false;
    private final PanelPhysics sheetPhysics = new PanelPhysics();

    // In-window symmetric centered modal overlay (scale+alpha fade in <-> out)
    private View modalScrim;
    private FrameLayout modalHost;
    private boolean modalOpen = false;

    // On-demand offline HTML/SVG Artifact sandbox overlay (created on tap, destroyed on close!)
    private FrameLayout artifactOverlay;
    private WebView artifactWebView;
    private boolean artifactOpen = false;

    // Zero-twitch streaming auto-scroll state
    private boolean autoScrollPinned = true;
    private boolean userTouchingChat = false;
    private volatile boolean streamFrameScheduled = false;
    private final Choreographer.FrameCallback streamFrameCb = new Choreographer.FrameCallback() {
        @Override
        public void doFrame(long frameTimeNanos) {
            if (activeGenCancelled == null) {
                streamFrameScheduled = false;
                return;
            }
            long now = System.currentTimeMillis();
            if (now - lastStreamRenderMs < 24L) {
                Choreographer.getInstance().postFrameCallback(this);
                return;
            }
            streamFrameScheduled = false;
            lastStreamRenderMs = now;
            if (streamingMdView != null && streamingMsg != null) {
                streamingMdView.bind(streamingMsg, true);
            }
        }
    };

    // Live references inside Engine bottom sheet (cleared on close)
    private TextView engineModalLogView;
    private TextView engineModalRamText;
    private TextView engineModalToggleBtn;

    // Engine & direct Binder streaming state
    private final Handler handler = new Handler(Looper.getMainLooper());
    private volatile IBinder engineBinder = null;
    private boolean serviceBound = false;
    private volatile boolean engineHealthy = false;
    private volatile boolean engineStarting = false;
    private int selectedPresetIdx = 0;
    private String runningPresetKey = null;
    private String selectedModelPath = EngineService.MODEL_HEX;
    private String runningModelPath = null;
    private String pendingSwitchModelPath = null;
    private double lastAvailGb = 0.0;

    private volatile AtomicBoolean activeGenCancelled = null;
    private String streamingMsgId;
    private NativeMarkdownView streamingMdView;
    private ChatStore.Message streamingMsg;
    private long lastStreamRenderMs = 0L;

    private final ServiceConnection engineConn = new ServiceConnection() {
        @Override
        public void onServiceConnected(ComponentName name, IBinder service) {
            engineBinder = service;
            pollEngineStatus();
        }

        @Override
        public void onServiceDisconnected(ComponentName name) {
            engineBinder = null;
            serviceBound = false;
            handler.post(() -> {
                if (engineHealthy || engineStarting) {
                    engineHealthy = false;
                    engineStarting = false;
                    abortGenerationLocalOnly();
                    refreshUiState();
                }
            });
        }
    };

    // Live prefill elapsed ticker (keeps prefill timer smoothly ticking even during a slow first chunk!)
    private final Runnable prefillTickTask = new Runnable() {
        @Override
        public void run() {
            if (activeGenCancelled != null && streamingMsg != null && streamingMsg.inPrefill) {
                if (streamingMdView != null) {
                    streamingMdView.bind(streamingMsg, true);
                }
                handler.postDelayed(this, 100L);
            }
        }
    };

    private final Runnable pollTask = new Runnable() {
        @Override
        public void run() {
            updateMemInfo();
            pollEngineStatus();
            handler.postDelayed(this, 800);
        }
    };

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    private GradientDrawable pill(int fill, int stroke, int strokePx, int radDp) {
        GradientDrawable d = new GradientDrawable();
        d.setShape(GradientDrawable.RECTANGLE);
        d.setColor(fill);
        d.setCornerRadius(dp(radDp));
        if (strokePx > 0) d.setStroke(strokePx, stroke);
        return d;
    }

    private GradientDrawable circle(int fill, int stroke, int strokePx) {
        GradientDrawable d = new GradientDrawable();
        d.setShape(GradientDrawable.OVAL);
        d.setColor(fill);
        if (strokePx > 0) d.setStroke(strokePx, stroke);
        return d;
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        store = new ChatStore(this);
        loadSavedPreset();
        pal = ThemePalette.resolve(this, store.settings.themeMode);
        styleSystemBars();
        buildRootUi();
        requestNotifIfNeeded();
        tryBindRunningEngine();
        handleIntent(getIntent());
        handler.post(pollTask);
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        handleIntent(intent);
    }

    @Override
    public void onConfigurationChanged(Configuration newConfig) {
        super.onConfigurationChanged(newConfig);
        if (store.settings.themeMode == 0) {
            rebuildForTheme();
        }
    }

    private void rebuildForTheme() {
        if (artifactOpen) closeArtifactPreview();
        String draft = inputEdit != null ? inputEdit.getText().toString() : "";
        pal = ThemePalette.resolve(this, store.settings.themeMode);
        styleSystemBars();
        buildRootUi();
        if (!draft.isEmpty() && inputEdit != null) {
            inputEdit.setText(draft);
            inputEdit.setSelection(draft.length());
        }
        refreshUiState();
    }

    private static final class ModelEntry {
        String path;
        String fileName;
        String title;
        String shortPill;
        String desc;
        String sizeLabel;
        int sortRank;
    }

    private List<ModelEntry> scanLocalModels() {
        List<ModelEntry> out = new ArrayList<>();
        File dir = new File(EngineService.MODELS_DIR);
        File[] files = dir.listFiles();
        if (files != null) {
            for (File f : files) {
                if (!f.isFile()) continue;
                String name = f.getName();
                if (!name.toLowerCase(Locale.US).endsWith(".q4hex") || name.startsWith("_tmp_") || name.startsWith(".")) continue;
                ModelEntry m = new ModelEntry();
                m.path = f.getAbsolutePath();
                m.fileName = name;
                m.sizeLabel = String.format(Locale.US, "%.2f GiB", f.length() / (1024.0 * 1024.0 * 1024.0));
                String low = name.toLowerCase(Locale.US);
                if (low.contains("official")) {
                    m.sortRank = 0;
                    m.title = "官方原版 · Qwen4-35B-A3B";
                    m.shortPill = "原版";
                    m.desc = "原始官方基准权重 · 无消融 LoRA";
                } else if (low.contains("heretic")) {
                    m.sortRank = 1;
                    m.title = "Heretic-v3 · 解除限制";
                    m.shortPill = "Heretic";
                    m.desc = "Compact 基底 + Heretic-v3 LoRA";
                } else if (low.contains("huihui")) {
                    m.sortRank = 2;
                    m.title = "Huihui-AI · 解除限制";
                    m.shortPill = "Huihui";
                    m.desc = "UD-IQ2_XXS 高保真 MoE 转换";
                } else {
                    m.sortRank = 3;
                    m.title = name.substring(0, name.length() - 6);
                    m.shortPill = EngineService.shortModelLabel(m.path);
                    m.desc = name;
                }
                out.add(m);
            }
        }
        java.util.Collections.sort(out, (a, b) -> {
            if (a.sortRank != b.sortRank) return Integer.compare(a.sortRank, b.sortRank);
            return a.fileName.compareToIgnoreCase(b.fileName);
        });
        return out;
    }

    private String currentDisplayModelPath() {
        if ((engineHealthy || engineStarting) && runningModelPath != null && !runningModelPath.isEmpty()) {
            return runningModelPath;
        }
        return selectedModelPath != null ? selectedModelPath : EngineService.MODEL_HEX;
    }

    private void loadSavedPreset() {
        SharedPreferences sp = getSharedPreferences(PREFS_NAME, MODE_PRIVATE);
        String key = sp.getString(PREF_PRESET, PRESET_KEYS[0]);
        for (int i = 0; i < PRESET_KEYS.length; i++) {
            if (PRESET_KEYS[i].equals(key)) { selectedPresetIdx = i; break; }
        }
        String mp = sp.getString(PREF_MODEL_PATH, EngineService.MODEL_HEX);
        if (mp != null && new File(mp).exists()) {
            selectedModelPath = mp;
        } else {
            List<ModelEntry> avail = scanLocalModels();
            selectedModelPath = avail.isEmpty() ? EngineService.MODEL_HEX : avail.get(0).path;
        }
    }

    private void savePreset(int idx) {
        selectedPresetIdx = idx;
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
                .edit().putString(PREF_PRESET, PRESET_KEYS[idx]).apply();
    }

    private void saveSelectedModel(String path) {
        if (path == null || path.trim().isEmpty()) return;
        selectedModelPath = path;
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
                .edit().putString(PREF_MODEL_PATH, path).apply();
    }

    private void styleSystemBars() {
        try {
            Window w = getWindow();
            w.addFlags(WindowManager.LayoutParams.FLAG_DRAWS_SYSTEM_BAR_BACKGROUNDS);
            w.setStatusBarColor(pal.bg);
            w.setNavigationBarColor(pal.bg);
            if (Build.VERSION.SDK_INT >= 30) {
                WindowInsetsController ic = w.getInsetsController();
                if (ic != null) {
                    int flags = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS
                            | WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS;
                    ic.setSystemBarsAppearance(pal.dark ? 0 : flags, flags);
                }
            }
        } catch (Throwable ignored) {}
    }

    private void handleIntent(Intent intent) {
        if (intent == null) return;
        String mime = intent.getType();
        if (Intent.ACTION_SEND.equals(intent.getAction())
                && mime != null && mime.toLowerCase(Locale.US).startsWith("text/plain")) {
            CharSequence sharedCs = intent.getCharSequenceExtra(Intent.EXTRA_TEXT);
            if (sharedCs != null) {
                String shared = sharedCs.toString().trim();
                if (!shared.isEmpty() && inputEdit != null) {
                    String existing = inputEdit.getText() != null ? inputEdit.getText().toString() : "";
                    String merged = existing.trim().isEmpty() ? shared : (existing + "\n" + shared);
                    inputEdit.setText(merged);
                    inputEdit.setSelection(merged.length());
                    inputEdit.requestFocus();
                    refreshUiState();
                    Toast.makeText(this, "已填入分享文本", Toast.LENGTH_SHORT).show();
                }
            }
            return;
        }
        String action = intent.getStringExtra("cmd");
        String preset = intent.getStringExtra(EngineService.EXTRA_PRESET);
        String modelPath = intent.getStringExtra(EngineService.EXTRA_MODEL_PATH);
        int nDraft = intent.getIntExtra(EngineService.EXTRA_NDRAFT, Integer.MIN_VALUE);

        if ("stop".equals(action)) {
            stopEngine();
            return;
        }
        if ("preview_artifact".equals(action)) {
            String html = intent.getStringExtra("html");
            if (html != null && !html.isEmpty()) {
                openArtifactPreview("html", html);
            }
            return;
        }
        if ("start".equals(action)) {
            String key = (preset != null) ? preset : PRESET_KEYS[selectedPresetIdx];
            if (preset != null) {
                for (int i = 0; i < PRESET_KEYS.length; i++) {
                    if (PRESET_KEYS[i].equals(preset)) { savePreset(i); break; }
                }
            }
            String targetModel = (modelPath != null && !modelPath.trim().isEmpty()) ? modelPath.trim() : selectedModelPath;
            saveSelectedModel(targetModel);
            if (engineHealthy || engineStarting) {
                if (!targetModel.equals(runningModelPath) || !key.equals(runningPresetKey)) {
                    switchToModelAndPreset(targetModel, selectedPresetIdx);
                }
            } else {
                startEngineWith(key, nDraft, targetModel);
            }
            return;
        }
        boolean autostart = intent.getBooleanExtra("autostart", false);
        if (autostart && hasStoragePerm() && new File(selectedModelPath).exists() && !engineHealthy && !engineStarting) {
            startEngineFromUi();
        }
    }

    // =========================================================================
    // ROOT MINIMALIST UI CONSTRUCTION (ZERO WEBVIEW)
    // =========================================================================
    private void buildRootUi() {
        FrameLayout rootOverlay = new FrameLayout(this);
        rootOverlay.setBackgroundColor(pal.bg);
        rootOverlay.setFitsSystemWindows(true);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(pal.bg);

        // 1. SINGLE MINIMAL TOP BAR (~48dp)
        FrameLayout topBar = new FrameLayout(this);
        topBar.setPadding(dp(14), dp(6), dp(14), dp(6));

        FrameLayout menuBtn = makeCircleIconBtn(Icons.Kind.MENU, 38, 19);
        menuBtn.setOnClickListener(v -> openHistoryDrawer());
        FrameLayout.LayoutParams mbLp = new FrameLayout.LayoutParams(dp(38), dp(38), Gravity.START | Gravity.CENTER_VERTICAL);
        topBar.addView(menuBtn, mbLp);

        // Centered floating pill: [● Qwen4 ▾] -> opens Engine Control Sheet
        LinearLayout modelPill = new LinearLayout(this);
        modelPill.setOrientation(LinearLayout.HORIZONTAL);
        modelPill.setGravity(Gravity.CENTER_VERTICAL);
        modelPill.setPadding(dp(13), dp(7), dp(11), dp(7));
        modelPill.setBackground(pill(pal.surfacePill, pal.divider, dp(1), 99));
        modelPill.setOnClickListener(v -> openEngineSheet());

        topStatusDot = new View(this);
        LinearLayout.LayoutParams dLp = new LinearLayout.LayoutParams(dp(7), dp(7));
        dLp.rightMargin = dp(7);
        modelPill.addView(topStatusDot, dLp);

        topModelLabel = new TextView(this);
        topModelLabel.setText("Qwen4");
        topModelLabel.setTextColor(pal.textPrimary);
        topModelLabel.setTextSize(14.5f);
        topModelLabel.setTypeface(null, Typeface.BOLD);
        modelPill.addView(topModelLabel);

        ImageView chev = new ImageView(this);
        chev.setImageDrawable(Icons.of(Icons.Kind.CHEVRON_DOWN, pal.textSecondary, dp(14)));
        LinearLayout.LayoutParams chLp = new LinearLayout.LayoutParams(dp(14), dp(14));
        chLp.leftMargin = dp(5);
        modelPill.addView(chev, chLp);

        topBar.addView(modelPill, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.CENTER));

        FrameLayout newChatBtn = makeCircleIconBtn(Icons.Kind.NEW_CHAT, 38, 18);
        newChatBtn.setOnClickListener(v -> startNewChat());
        topBar.addView(newChatBtn, new FrameLayout.LayoutParams(dp(38), dp(38), Gravity.END | Gravity.CENTER_VERTICAL));

        root.addView(topBar, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(50)));

        // Optional permission banner (GONE once granted -> zero vertical space)
        permBanner = new TextView(this);
        permBanner.setText("授予文件访问权限以加载本地模型");
        permBanner.setTextColor(pal.accentFg);
        permBanner.setTextSize(12.5f);
        permBanner.setTypeface(null, Typeface.BOLD);
        permBanner.setGravity(Gravity.CENTER);
        permBanner.setPadding(dp(12), dp(8), dp(12), dp(8));
        permBanner.setBackgroundColor(pal.statusLoading);
        permBanner.setOnClickListener(v -> requestStoragePerm());
        permBanner.setVisibility(hasStoragePerm() ? View.GONE : View.VISIBLE);
        root.addView(permBanner, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        // 2. MAIN CONTENT (Welcome Screen OR Chat Feed -> >90% screen height!)
        centerContainer = new FrameLayout(this);

        welcomeScroll = buildWelcomeView();
        centerContainer.addView(welcomeScroll, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        chatScroll = new ChatScrollView();
        chatScroll.setFillViewport(true);
        chatScroll.setVerticalScrollBarEnabled(false);
        chatFeed = new LinearLayout(this);
        chatFeed.setOrientation(LinearLayout.VERTICAL);
        chatFeed.setPadding(dp(18), dp(8), dp(18), dp(16));
        // Synchronously pin scroll inside the exact layout pass BEFORE draw -> zero twitching!
        chatFeed.addOnLayoutChangeListener((v, l, t, r, b, ol, ot, or, ob) -> {
            if (activeGenCancelled != null && autoScrollPinned && !userTouchingChat && chatScroll != null) {
                int maxScroll = Math.max(0, (b - t) - chatScroll.getHeight());
                if (chatScroll.getScrollY() != maxScroll) {
                    chatScroll.scrollTo(0, maxScroll);
                }
            }
        });
        chatScroll.addView(chatFeed, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        centerContainer.addView(chatScroll, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        root.addView(centerContainer, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        // 3. FLOATING CAPSULE COMPOSER
        composerWrap = buildComposer();
        root.addView(composerWrap, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        rootOverlay.addView(root, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        // 4. IN-WINDOW LEFT SLIDE-OUT HISTORY DRAWER (symmetric left->right open, right->left close + swipe!)
        drawerWidthPx = (int) (getResources().getDisplayMetrics().widthPixels * 0.82f);
        drawerScrim = new View(this);
        drawerScrim.setBackgroundColor(0xFF000000);
        drawerScrim.setElevation(dp(15));
        drawerScrim.setAlpha(0f);
        drawerScrim.setVisibility(View.GONE);
        drawerScrim.setOnClickListener(v -> closeHistoryDrawer(null));
        rootOverlay.addView(drawerScrim, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        drawerPanel = new SwipeableDrawerLayout();
        drawerPanel.setOrientation(LinearLayout.VERTICAL);
        drawerPanel.setClickable(true);
        GradientDrawable drawerBg = new GradientDrawable();
        drawerBg.setShape(GradientDrawable.RECTANGLE);
        drawerBg.setColor(pal.bgElevated);
        float r = dp(20);
        drawerBg.setCornerRadii(new float[]{0f, 0f, r, r, r, r, 0f, 0f});
        drawerPanel.setBackground(drawerBg);
        drawerPanel.setElevation(dp(16));
        drawerPanel.setPadding(dp(16), dp(18), dp(16), dp(16));
        drawerPanel.setTranslationX(-drawerWidthPx);
        drawerPanel.setVisibility(View.GONE);
        rootOverlay.addView(drawerPanel, new FrameLayout.LayoutParams(
                drawerWidthPx, ViewGroup.LayoutParams.MATCH_PARENT, Gravity.START));
        drawerOpen = false;

        // 5. IN-WINDOW BOTTOM SHEET OVERLAY (symmetric slide-up open, slide-down close + pull-down dismiss!)
        bottomScrim = new View(this);
        bottomScrim.setBackgroundColor(0xFF000000);
        bottomScrim.setElevation(dp(17));
        bottomScrim.setAlpha(0f);
        bottomScrim.setVisibility(View.GONE);
        bottomScrim.setOnClickListener(v -> closeBottomSheet(null));
        rootOverlay.addView(bottomScrim, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        bottomSheetHost = new SwipeableBottomSheetLayout();
        bottomSheetHost.setOrientation(LinearLayout.VERTICAL);
        bottomSheetHost.setClickable(true);
        GradientDrawable sheetBg = new GradientDrawable();
        sheetBg.setShape(GradientDrawable.RECTANGLE);
        sheetBg.setColor(pal.bgElevated);
        float sr = dp(24);
        sheetBg.setCornerRadii(new float[]{sr, sr, sr, sr, 0f, 0f, 0f, 0f});
        sheetBg.setStroke(dp(1), pal.divider);
        bottomSheetHost.setBackground(sheetBg);
        bottomSheetHost.setElevation(dp(18));
        bottomSheetHost.setVisibility(View.GONE);

        // Centered subtle drag handle pill
        FrameLayout handleWrap = new FrameLayout(this);
        handleWrap.setPadding(0, dp(10), 0, dp(6));
        View handleBar = new View(this);
        handleBar.setBackground(pill(pal.divider, 0, 0, 99));
        handleWrap.addView(handleBar, new FrameLayout.LayoutParams(dp(38), dp(4), Gravity.CENTER));
        bottomSheetHost.addView(handleWrap, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        bottomContentSlot = new FrameLayout(this);
        bottomSheetHost.addView(bottomContentSlot, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        rootOverlay.addView(bottomSheetHost, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM));
        bottomSheetOpen = false;
        clearEngineSheetRefs();

        // 6. IN-WINDOW CENTERED MODAL OVERLAY (symmetric scale+alpha in/out, stacks above drawer/sheets!)
        modalScrim = new View(this);
        modalScrim.setBackgroundColor(0xFF000000);
        modalScrim.setElevation(dp(21));
        modalScrim.setAlpha(0f);
        modalScrim.setVisibility(View.GONE);
        modalScrim.setOnClickListener(v -> closeCenterModal(null));
        rootOverlay.addView(modalScrim, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        modalHost = new FrameLayout(this);
        modalHost.setClickable(true);
        modalHost.setElevation(dp(22));
        modalHost.setVisibility(View.GONE);
        int modalW = (int) (getResources().getDisplayMetrics().widthPixels * 0.88f);
        rootOverlay.addView(modalHost, new FrameLayout.LayoutParams(
                modalW, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.CENTER));
        modalOpen = false;

        // 7. FULLSCREEN OFFLINE HTML/SVG ARTIFACT SANDBOX OVERLAY
        artifactOverlay = new FrameLayout(this);
        artifactOverlay.setBackgroundColor(pal.bg);
        artifactOverlay.setClickable(true);
        artifactOverlay.setElevation(dp(26));
        artifactOverlay.setVisibility(View.GONE);
        rootOverlay.addView(artifactOverlay, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
        artifactOpen = false;
        destroyArtifactWebView();

        setContentView(rootOverlay);
        refreshUiState();
        renderFeed();
    }

    private final class ChatScrollView extends ScrollView {
        ChatScrollView() {
            super(MainActivity.this);
        }

        @Override
        public void requestChildFocus(View child, View focused) {
            // Prevent live-updating TextViews from hijacking scroll position during streaming!
            if (activeGenCancelled != null) return;
            super.requestChildFocus(child, focused);
        }

        @Override
        public boolean requestChildRectangleOnScreen(View child, Rect rectangle, boolean immediate) {
            if (activeGenCancelled != null) return false;
            return super.requestChildRectangleOnScreen(child, rectangle, immediate);
        }

        @Override
        public boolean dispatchTouchEvent(MotionEvent ev) {
            int act = ev.getActionMasked();
            if (act == MotionEvent.ACTION_DOWN) {
                userTouchingChat = true;
            } else if (act == MotionEvent.ACTION_UP || act == MotionEvent.ACTION_CANCEL) {
                userTouchingChat = false;
                updateAutoScrollPinState();
            }
            return super.dispatchTouchEvent(ev);
        }

        @Override
        protected void onScrollChanged(int l, int t, int oldl, int oldt) {
            super.onScrollChanged(l, t, oldl, oldt);
            if (userTouchingChat) {
                if (t < oldt) {
                    // User intentionally scrolled upward -> immediately release auto-follow!
                    autoScrollPinned = false;
                } else {
                    updateAutoScrollPinState();
                }
            }
        }

        private void updateAutoScrollPinState() {
            if (chatFeed == null) return;
            int maxScroll = Math.max(0, chatFeed.getHeight() - getHeight());
            if (getScrollY() >= maxScroll - dp(28)) {
                autoScrollPinned = true;
            } else if (getScrollY() < maxScroll - dp(56)) {
                autoScrollPinned = false;
            }
        }
    }

    private interface FloatCb { void onValue(float v); }

    /**
     * 120Hz Choreographer-driven panel physics supporting BOTH:
     * 1. Cubic Bezier transitions (tap/button/Back open & close)
     * 2. Analytical critically-damped springs preserving 100% exact finger VelocityTracker momentum (C1 continuous!)
     */
    private static final class PanelPhysics implements Choreographer.FrameCallback {
        private boolean running = false;
        private boolean springMode = false;
        private long startNanos;
        private FloatCb onUpdate;
        private Runnable onEnd;

        // Bezier fields
        private float bFrom, bTo;
        private double bDurSec;
        private PathInterpolator bCurve;

        // Spring fields: x(t) = (x0 + (v0 + w0*x0)*t) * exp(-w0*t)
        private double sTarget, sX0, sV0, sB, sW0;
        private float sMin, sMax;
        private boolean sFinishMin, sFinishMax;

        boolean isRunning() { return running; }

        void cancel() {
            if (running) {
                running = false;
                Choreographer.getInstance().removeFrameCallback(this);
            }
            onUpdate = null;
            onEnd = null;
        }

        void animateBezier(float from, float to, long durationMs, PathInterpolator curve,
                           FloatCb updateCb, Runnable endCb) {
            cancel();
            running = true;
            springMode = false;
            bFrom = from;
            bTo = to;
            bDurSec = Math.max(0.05, durationMs / 1000.0);
            bCurve = curve;
            onUpdate = updateCb;
            onEnd = endCb;
            startNanos = System.nanoTime();
            Choreographer.getInstance().postFrameCallback(this);
        }

        void animateSpring(float startPos, float springTarget, float velocityPxPerSec, float omega0,
                           float minClamp, float maxClamp, boolean finishAtMin, boolean finishAtMax,
                           FloatCb updateCb, Runnable endCb) {
            cancel();
            running = true;
            springMode = true;
            sTarget = springTarget;
            sX0 = startPos - springTarget;
            sV0 = velocityPxPerSec;
            sW0 = omega0;
            sB = sV0 + sW0 * sX0;
            sMin = minClamp;
            sMax = maxClamp;
            sFinishMin = finishAtMin;
            sFinishMax = finishAtMax;
            onUpdate = updateCb;
            onEnd = endCb;
            startNanos = System.nanoTime();
            Choreographer.getInstance().postFrameCallback(this);
        }

        @Override
        public void doFrame(long frameTimeNanos) {
            if (!running) return;
            double t = Math.max(0.0, (frameTimeNanos - startNanos) * 1e-9);
            float pos;
            boolean done = false;

            if (!springMode) {
                float frac = (float) Math.min(1.0, t / bDurSec);
                pos = bFrom + (bTo - bFrom) * bCurve.getInterpolation(frac);
                done = (frac >= 1f);
            } else {
                double decay = Math.exp(-sW0 * t);
                double xt = (sX0 + sB * t) * decay;
                double vt = (sV0 - sW0 * sB * t) * decay;
                pos = (float) (sTarget + xt);
                if (sFinishMax && pos >= sMax) {
                    pos = sMax;
                    done = true;
                } else if (sFinishMin && pos <= sMin) {
                    pos = sMin;
                    done = true;
                } else {
                    pos = Math.max(sMin, Math.min(sMax, pos));
                    if ((Math.abs(xt) < 0.5 && Math.abs(vt) < 25.0) || t > 0.70) {
                        pos = Math.max(sMin, Math.min(sMax, (float) sTarget));
                        done = true;
                    }
                }
            }

            FloatCb upd = onUpdate;
            Runnable end = onEnd;
            if (upd != null) upd.onValue(pos);

            if (done) {
                running = false;
                onUpdate = null;
                onEnd = null;
                if (end != null) end.run();
            } else if (running) {
                Choreographer.getInstance().postFrameCallback(this);
            }
        }
    }

    private static void trackScreenVelocity(VelocityTracker vt, MotionEvent ev) {
        if (vt == null) return;
        MotionEvent copy = MotionEvent.obtain(ev);
        copy.setLocation(ev.getRawX(), ev.getRawY());
        vt.addMovement(copy);
        copy.recycle();
    }

    private void applyDrawerOffset(float tx) {
        if (drawerPanel == null || drawerScrim == null) return;
        drawerPanel.setTranslationX(tx);
        float frac = 1f + tx / (float) Math.max(1, drawerWidthPx);
        drawerScrim.setAlpha(0.55f * Math.max(0f, Math.min(1f, frac)));
    }

    private void applyBottomSheetOffset(float ty) {
        if (bottomSheetHost == null || bottomScrim == null) return;
        bottomSheetHost.setTranslationY(ty);
        int h = bottomSheetHost.getHeight();
        if (h <= 0) h = Math.max(dp(260), bottomSheetHost.getMeasuredHeight());
        float frac = 1f - ty / (float) Math.max(1, h);
        bottomScrim.setAlpha(0.55f * Math.max(0f, Math.min(1f, frac)));
    }

    private final class SwipeableDrawerLayout extends LinearLayout {
        private final int slop;
        private final int minFlingVel;
        private final int maxFlingVel;
        private float downX, downY, dragAnchorX, dragStartTx;
        private boolean dragging = false;
        private VelocityTracker vt;

        SwipeableDrawerLayout() {
            super(MainActivity.this);
            ViewConfiguration vc = ViewConfiguration.get(MainActivity.this);
            slop = vc.getScaledTouchSlop();
            minFlingVel = Math.max(vc.getScaledMinimumFlingVelocity(), dp(260));
            maxFlingVel = vc.getScaledMaximumFlingVelocity();
        }

        private void resetTracker() {
            if (vt != null) { vt.recycle(); vt = null; }
        }

        @Override
        public boolean onInterceptTouchEvent(MotionEvent ev) {
            if (!drawerOpen && !drawerPhysics.isRunning()) return false;
            switch (ev.getActionMasked()) {
                case MotionEvent.ACTION_DOWN:
                    resetTracker();
                    vt = VelocityTracker.obtain();
                    trackScreenVelocity(vt, ev);
                    downX = ev.getRawX();
                    downY = ev.getRawY();
                    dragging = false;
                    if (drawerPhysics.isRunning()) {
                        drawerPhysics.cancel();
                        drawerOpen = true;
                    }
                    return false;
                case MotionEvent.ACTION_MOVE: {
                    trackScreenVelocity(vt, ev);
                    float dx = ev.getRawX() - downX;
                    float dy = ev.getRawY() - downY;
                    if ((dx < -slop || (getTranslationX() < -1f && Math.abs(dx) > slop))
                            && Math.abs(dx) > Math.abs(dy) * 1.2f) {
                        dragging = true;
                        dragAnchorX = ev.getRawX();
                        dragStartTx = getTranslationX();
                        return true;
                    }
                    return false;
                }
                case MotionEvent.ACTION_UP:
                case MotionEvent.ACTION_CANCEL:
                    dragging = false;
                    resetTracker();
                    return false;
            }
            return false;
        }

        @Override
        public boolean onTouchEvent(MotionEvent ev) {
            if (!drawerOpen && !drawerPhysics.isRunning()) return false;
            if (vt == null) {
                vt = VelocityTracker.obtain();
                trackScreenVelocity(vt, ev);
            } else if (ev.getActionMasked() != MotionEvent.ACTION_DOWN) {
                trackScreenVelocity(vt, ev);
            }
            switch (ev.getActionMasked()) {
                case MotionEvent.ACTION_DOWN:
                    if (drawerPhysics.isRunning()) {
                        drawerPhysics.cancel();
                        drawerOpen = true;
                    }
                    downX = ev.getRawX();
                    downY = ev.getRawY();
                    dragAnchorX = downX;
                    dragStartTx = getTranslationX();
                    return true;
                case MotionEvent.ACTION_MOVE: {
                    float dx = ev.getRawX() - downX;
                    if (!dragging && (dx < -slop || (getTranslationX() < -1f && Math.abs(dx) > slop))) {
                        dragging = true;
                        dragAnchorX = ev.getRawX();
                        dragStartTx = getTranslationX();
                    }
                    if (dragging) {
                        float tx = Math.min(0f, Math.max(-drawerWidthPx, dragStartTx + (ev.getRawX() - dragAnchorX)));
                        applyDrawerOffset(tx);
                    }
                    return true;
                }
                case MotionEvent.ACTION_UP:
                case MotionEvent.ACTION_CANCEL: {
                    float vx = 0f;
                    if (ev.getActionMasked() == MotionEvent.ACTION_UP && vt != null) {
                        vt.computeCurrentVelocity(1000, maxFlingVel);
                        vx = vt.getXVelocity();
                    }
                    resetTracker();
                    if (dragging || getTranslationX() < -1f) {
                        dragging = false;
                        float curX = getTranslationX();
                        float projectedX = curX + vx * 0.12f;
                        boolean shouldClose = (vx < -minFlingVel)
                                || (vx <= minFlingVel && projectedX < -drawerWidthPx * 0.30f);
                        if (shouldClose) {
                            closeHistoryDrawerWithVelocity(vx, null);
                        } else {
                            drawerOpen = true;
                            float w0 = (vx > 0f)
                                    ? Math.max(20f, Math.min(42f, Math.abs(vx) / Math.max(24f, Math.abs(curX))))
                                    : 20f;
                            drawerPhysics.animateSpring(curX, 0f, vx, w0, -drawerWidthPx, 0f, false, false,
                                    MainActivity.this::applyDrawerOffset, null);
                        }
                    }
                    return true;
                }
            }
            return super.onTouchEvent(ev);
        }
    }

    private final class SwipeableBottomSheetLayout extends LinearLayout {
        private final int slop;
        private final int minFlingVel;
        private final int maxFlingVel;
        private float downX, downY, dragAnchorY, dragStartTy;
        private boolean dragging = false;
        private boolean blockedByControl = false;
        private VelocityTracker vt;

        SwipeableBottomSheetLayout() {
            super(MainActivity.this);
            ViewConfiguration vc = ViewConfiguration.get(MainActivity.this);
            slop = vc.getScaledTouchSlop();
            minFlingVel = Math.max(vc.getScaledMinimumFlingVelocity(), dp(260));
            maxFlingVel = vc.getScaledMaximumFlingVelocity();
        }

        private void resetTracker() {
            if (vt != null) { vt.recycle(); vt = null; }
        }

        @Override
        protected void onMeasure(int widthMeasureSpec, int heightMeasureSpec) {
            int maxH = MeasureSpec.getSize(heightMeasureSpec);
            int mode = MeasureSpec.getMode(heightMeasureSpec);
            int cap = (int) (getResources().getDisplayMetrics().heightPixels * 0.84f);
            if (maxH > 0) cap = Math.min(maxH, cap);
            if (cap > 0 && mode != MeasureSpec.EXACTLY) {
                heightMeasureSpec = MeasureSpec.makeMeasureSpec(cap, MeasureSpec.AT_MOST);
            }
            super.onMeasure(widthMeasureSpec, heightMeasureSpec);
        }

        @Override
        protected void measureChildWithMargins(View child, int parentWidthMeasureSpec, int widthUsed,
                                               int parentHeightMeasureSpec, int heightUsed) {
            if (child == bottomContentSlot) {
                heightUsed += dp(24);
            }
            super.measureChildWithMargins(child, parentWidthMeasureSpec, widthUsed, parentHeightMeasureSpec, heightUsed);
        }

        @Override
        public boolean onInterceptTouchEvent(MotionEvent ev) {
            if (!bottomSheetOpen && !sheetPhysics.isRunning()) return false;
            switch (ev.getActionMasked()) {
                case MotionEvent.ACTION_DOWN:
                    resetTracker();
                    vt = VelocityTracker.obtain();
                    trackScreenVelocity(vt, ev);
                    downX = ev.getRawX();
                    downY = ev.getRawY();
                    dragging = false;
                    blockedByControl = isTouchInsideSeekBar(this, downX, downY);
                    if (sheetPhysics.isRunning()) {
                        sheetPhysics.cancel();
                        bottomSheetOpen = true;
                    }
                    return false;
                case MotionEvent.ACTION_MOVE: {
                    if (blockedByControl) return false;
                    trackScreenVelocity(vt, ev);
                    float dx = ev.getRawX() - downX;
                    float dy = ev.getRawY() - downY;
                    if ((dy > slop || (getTranslationY() > 1f && Math.abs(dy) > slop))
                            && Math.abs(dy) > Math.abs(dx) * 1.25f
                            && !canAnyChildScrollUp(this, downX, downY)) {
                        dragging = true;
                        dragAnchorY = ev.getRawY();
                        dragStartTy = getTranslationY();
                        return true;
                    }
                    return false;
                }
                case MotionEvent.ACTION_UP:
                case MotionEvent.ACTION_CANCEL:
                    dragging = false;
                    blockedByControl = false;
                    resetTracker();
                    return false;
            }
            return false;
        }

        @Override
        public boolean onTouchEvent(MotionEvent ev) {
            if (!bottomSheetOpen && !sheetPhysics.isRunning()) return false;
            if (vt == null) {
                vt = VelocityTracker.obtain();
                trackScreenVelocity(vt, ev);
            } else if (ev.getActionMasked() != MotionEvent.ACTION_DOWN) {
                trackScreenVelocity(vt, ev);
            }
            switch (ev.getActionMasked()) {
                case MotionEvent.ACTION_DOWN:
                    if (sheetPhysics.isRunning()) {
                        sheetPhysics.cancel();
                        bottomSheetOpen = true;
                    }
                    downX = ev.getRawX();
                    downY = ev.getRawY();
                    dragAnchorY = downY;
                    dragStartTy = getTranslationY();
                    return true;
                case MotionEvent.ACTION_MOVE: {
                    float dy = ev.getRawY() - downY;
                    if (!dragging && (dy > slop || (getTranslationY() > 1f && Math.abs(dy) > slop))) {
                        dragging = true;
                        dragAnchorY = ev.getRawY();
                        dragStartTy = getTranslationY();
                    }
                    if (dragging) {
                        int h = Math.max(dp(240), getHeight());
                        float ty = Math.max(0f, Math.min(h, dragStartTy + (ev.getRawY() - dragAnchorY)));
                        applyBottomSheetOffset(ty);
                    }
                    return true;
                }
                case MotionEvent.ACTION_UP:
                case MotionEvent.ACTION_CANCEL: {
                    float vy = 0f;
                    if (ev.getActionMasked() == MotionEvent.ACTION_UP && vt != null) {
                        vt.computeCurrentVelocity(1000, maxFlingVel);
                        vy = vt.getYVelocity();
                    }
                    resetTracker();
                    if (dragging || getTranslationY() > 1f) {
                        dragging = false;
                        int h = Math.max(dp(240), getHeight());
                        float curY = getTranslationY();
                        float projectedY = curY + vy * 0.12f;
                        boolean shouldClose = (vy > minFlingVel)
                                || (vy >= -minFlingVel && projectedY > Math.min(dp(140), h * 0.30f));
                        if (shouldClose) {
                            closeBottomSheetWithVelocity(vy, null);
                        } else {
                            bottomSheetOpen = true;
                            float w0 = (vy < 0f)
                                    ? Math.max(20f, Math.min(42f, Math.abs(vy) / Math.max(24f, curY)))
                                    : 20f;
                            sheetPhysics.animateSpring(curY, 0f, vy, w0, 0f, h, false, false,
                                    MainActivity.this::applyBottomSheetOffset, null);
                        }
                    }
                    return true;
                }
            }
            return super.onTouchEvent(ev);
        }
    }

    private static boolean canAnyChildScrollUp(View view, float rawX, float rawY) {
        if (view == null || view.getVisibility() != View.VISIBLE) return false;
        int[] loc = new int[2];
        view.getLocationOnScreen(loc);
        if (rawX < loc[0] || rawX > loc[0] + view.getWidth()
                || rawY < loc[1] || rawY > loc[1] + view.getHeight()) {
            return false;
        }
        if (view.canScrollVertically(-1)) return true;
        if (view instanceof ViewGroup) {
            ViewGroup vg = (ViewGroup) view;
            for (int i = vg.getChildCount() - 1; i >= 0; i--) {
                if (canAnyChildScrollUp(vg.getChildAt(i), rawX, rawY)) return true;
            }
        }
        return false;
    }

    private static boolean isTouchInsideSeekBar(View view, float rawX, float rawY) {
        if (view == null || view.getVisibility() != View.VISIBLE) return false;
        int[] loc = new int[2];
        view.getLocationOnScreen(loc);
        if (rawX < loc[0] || rawX > loc[0] + view.getWidth()
                || rawY < loc[1] || rawY > loc[1] + view.getHeight()) {
            return false;
        }
        if (view instanceof SeekBar) return true;
        if (view instanceof ViewGroup) {
            ViewGroup vg = (ViewGroup) view;
            for (int i = vg.getChildCount() - 1; i >= 0; i--) {
                if (isTouchInsideSeekBar(vg.getChildAt(i), rawX, rawY)) return true;
            }
        }
        return false;
    }

    private void hideKeyboard() {
        try {
            InputMethodManager imm = (InputMethodManager) getSystemService(INPUT_METHOD_SERVICE);
            View focus = getCurrentFocus();
            if (imm != null) {
                imm.hideSoftInputFromWindow(
                        focus != null ? focus.getWindowToken() : getWindow().getDecorView().getWindowToken(), 0);
            }
        } catch (Throwable ignored) {}
    }

    private void clearEngineSheetRefs() {
        engineModalLogView = null;
        engineModalRamText = null;
        engineModalToggleBtn = null;
    }

    private FrameLayout makeCircleIconBtn(Icons.Kind kind, int sizeDp, int iconDp) {
        FrameLayout btn = new FrameLayout(this);
        btn.setBackground(circle(pal.surfacePill, pal.divider, dp(1)));
        ImageView iv = new ImageView(this);
        iv.setImageDrawable(Icons.of(kind, pal.textPrimary, dp(iconDp)));
        btn.addView(iv, new FrameLayout.LayoutParams(dp(iconDp), dp(iconDp), Gravity.CENTER));
        return btn;
    }

    // Editorial minimalist welcome / engine-start screen
    private ScrollView buildWelcomeView() {
        ScrollView sv = new ScrollView(this);
        sv.setFillViewport(true);
        sv.setVerticalScrollBarEnabled(false);

        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        col.setPadding(dp(28), dp(36), dp(28), dp(24));

        TextView title = new TextView(this);
        title.setText("Qwen4");
        title.setTextColor(pal.textPrimary);
        title.setTextSize(32f);
        title.setTypeface(null, Typeface.BOLD);
        title.setLetterSpacing(-0.03f);
        col.addView(title);

        TextView sub = new TextView(this);
        sub.setText("35B-A3B 本地离线推理引擎，直接在设备 NPU 上运行。");
        sub.setTextColor(pal.textSecondary);
        sub.setTextSize(15f);
        sub.setLineSpacing(dp(4), 1f);
        LinearLayout.LayoutParams sLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        sLp.topMargin = dp(8);
        sLp.bottomMargin = dp(34);
        col.addView(sub, sLp);

        col.addView(makeFeatureRow(Icons.Kind.CPU, "Hexagon v81 裸机加速",
                "HMX 矩阵引擎与 20.5B UFS Engram 异步流式协同，无需云端算力。"));
        col.addView(makeFeatureRow(Icons.Kind.LOCK, "100% 离线与隐私保护",
                "飞行模式下照常对话，所有上下文与记录仅存于本地设备。"));
        col.addView(makeFeatureRow(Icons.Kind.BOLT, "按需加载，随时释放内存",
                "点击启动约 6 秒就绪，随时点击顶部 Qwen4 停止并彻底归还内存。"));

        View pushDown = new View(this);
        col.addView(pushDown, new LinearLayout.LayoutParams(1, 0, 1f));

        welcomeSubHint = new TextView(this);
        welcomeSubHint.setTextColor(pal.textMuted);
        welcomeSubHint.setTextSize(12.5f);
        welcomeSubHint.setGravity(Gravity.CENTER);
        welcomeSubHint.setVisibility(View.GONE);
        LinearLayout.LayoutParams hLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        hLp.bottomMargin = dp(12);
        col.addView(welcomeSubHint, hLp);

        welcomeCtaBtn = new TextView(this);
        welcomeCtaBtn.setText("启动本地引擎");
        welcomeCtaBtn.setTextColor(pal.accentFg);
        welcomeCtaBtn.setTextSize(16f);
        welcomeCtaBtn.setTypeface(null, Typeface.BOLD);
        welcomeCtaBtn.setGravity(Gravity.CENTER);
        welcomeCtaBtn.setBackground(pill(pal.accentBg, 0, 0, 99));
        welcomeCtaBtn.setOnClickListener(v -> {
            if (engineStarting) stopEngine();
            else startEngineFromUi();
        });
        col.addView(welcomeCtaBtn, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(52)));

        TextView foot = new TextView(this);
        foot.setText("原生直连 · 离线 Artifact 预览 · 无网络权限 · 5 档思考预算");
        foot.setTextColor(pal.textMuted);
        foot.setTextSize(12f);
        foot.setGravity(Gravity.CENTER);
        LinearLayout.LayoutParams fLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        fLp.topMargin = dp(14);
        col.addView(foot, fLp);

        sv.addView(col, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
        return sv;
    }

    private LinearLayout makeFeatureRow(Icons.Kind icon, String title, String desc) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.TOP);

        ImageView iv = new ImageView(this);
        iv.setImageDrawable(Icons.of(icon, pal.textPrimary, dp(22)));
        LinearLayout.LayoutParams iLp = new LinearLayout.LayoutParams(dp(22), dp(22));
        iLp.topMargin = dp(2);
        iLp.rightMargin = dp(16);
        row.addView(iv, iLp);

        LinearLayout texts = new LinearLayout(this);
        texts.setOrientation(LinearLayout.VERTICAL);
        TextView t1 = new TextView(this);
        t1.setText(title);
        t1.setTextColor(pal.textPrimary);
        t1.setTextSize(15f);
        t1.setTypeface(null, Typeface.BOLD);
        texts.addView(t1);

        TextView t2 = new TextView(this);
        t2.setText(desc);
        t2.setTextColor(pal.textSecondary);
        t2.setTextSize(13.5f);
        t2.setLineSpacing(dp(3), 1f);
        LinearLayout.LayoutParams dLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        dLp.topMargin = dp(3);
        texts.addView(t2, dLp);

        row.addView(texts, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        LinearLayout.LayoutParams rLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        rLp.bottomMargin = dp(24);
        row.setLayoutParams(rLp);
        return row;
    }

    // Unified Floating Capsule Composer
    private LinearLayout buildComposer() {
        LinearLayout outer = new LinearLayout(this);
        outer.setOrientation(LinearLayout.VERTICAL);
        outer.setBackgroundColor(pal.bg);
        outer.setPadding(dp(12), dp(6), dp(12), dp(10));

        LinearLayout capsule = new LinearLayout(this);
        capsule.setOrientation(LinearLayout.VERTICAL);
        capsule.setBackground(pill(pal.surfacePill, pal.divider, dp(1), 24));
        capsule.setPadding(dp(16), dp(10), dp(10), dp(8));

        inputEdit = new EditText(this);
        inputEdit.setHint("向 Qwen4 提问…");
        inputEdit.setHintTextColor(pal.textMuted);
        inputEdit.setTextColor(pal.textPrimary);
        inputEdit.setTextSize(15.5f);
        inputEdit.setBackground(null);
        inputEdit.setPadding(0, dp(2), dp(6), dp(8));
        inputEdit.setMaxLines(5);
        inputEdit.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_MULTI_LINE | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);
        inputEdit.addTextChangedListener(new TextWatcher() {
            @Override public void beforeTextChanged(CharSequence s, int a, int b, int c) {}
            @Override public void onTextChanged(CharSequence s, int a, int b, int c) {}
            @Override public void afterTextChanged(Editable s) { updateSendBtnVisual(); }
        });
        capsule.addView(inputEdit, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        // Bottom tool strip inside capsule: [✦ 思考·标准 ▾] [🎛] --- [↑]
        LinearLayout tools = new LinearLayout(this);
        tools.setOrientation(LinearLayout.HORIZONTAL);
        tools.setGravity(Gravity.CENTER_VERTICAL);

        thinkChip = new LinearLayout(this);
        thinkChip.setOrientation(LinearLayout.HORIZONTAL);
        thinkChip.setGravity(Gravity.CENTER_VERTICAL);
        thinkChip.setPadding(dp(10), dp(6), dp(10), dp(6));
        thinkChip.setOnClickListener(v -> openThinkingSheet());

        thinkChipIcon = new ImageView(this);
        LinearLayout.LayoutParams tiLp = new LinearLayout.LayoutParams(dp(14), dp(14));
        tiLp.rightMargin = dp(5);
        thinkChip.addView(thinkChipIcon, tiLp);

        thinkChipText = new TextView(this);
        thinkChipText.setTextSize(12.5f);
        thinkChipText.setTypeface(null, Typeface.BOLD);
        thinkChip.addView(thinkChipText);
        tools.addView(thinkChip);

        // Sampling & System Prompt button
        FrameLayout tuneBtn = new FrameLayout(this);
        tuneBtn.setBackground(circle(pal.surfaceChip, 0, 0));
        ImageView tuneIv = new ImageView(this);
        tuneIv.setImageDrawable(Icons.of(Icons.Kind.SLIDERS, pal.textSecondary, dp(16)));
        tuneBtn.addView(tuneIv, new FrameLayout.LayoutParams(dp(16), dp(16), Gravity.CENTER));
        sysActiveDot = new View(this);
        sysActiveDot.setBackground(circle(pal.statusReady, 0, 0));
        FrameLayout.LayoutParams sdLp = new FrameLayout.LayoutParams(dp(6), dp(6), Gravity.TOP | Gravity.END);
        sdLp.topMargin = dp(5);
        sdLp.rightMargin = dp(5);
        tuneBtn.addView(sysActiveDot, sdLp);
        tuneBtn.setOnClickListener(v -> openParamsSheet());
        LinearLayout.LayoutParams tbLp = new LinearLayout.LayoutParams(dp(32), dp(32));
        tbLp.leftMargin = dp(8);
        tools.addView(tuneBtn, tbLp);

        tools.addView(new View(this), new LinearLayout.LayoutParams(0, 1, 1f));

        // Iconic circular Send (↑) / Stop (■) button
        sendBtn = new FrameLayout(this);
        sendBtnIcon = new ImageView(this);
        sendBtn.addView(sendBtnIcon, new FrameLayout.LayoutParams(dp(18), dp(18), Gravity.CENTER));
        sendBtn.setOnClickListener(v -> onSendOrStop());
        tools.addView(sendBtn, new LinearLayout.LayoutParams(dp(34), dp(34)));

        capsule.addView(tools);
        outer.addView(capsule);
        syncComposerControls();
        return outer;
    }

    private void syncComposerControls() {
        if (thinkChip == null) return;
        boolean on = store.settings.reasoningBudget != 0;
        thinkChip.setBackground(pill(on ? pal.accentBg : pal.surfaceChip, 0, 0, 99));
        int fg = on ? pal.accentFg : pal.textSecondary;
        thinkChipIcon.setImageDrawable(Icons.of(Icons.Kind.SPARK, fg, dp(14)));
        thinkChipText.setTextColor(fg);
        thinkChipText.setText(on ? ("思考 · " + store.settings.budgetShortLabel()) : "思考 · 关");

        boolean hasSys = store.settings.systemPrompt != null && !store.settings.systemPrompt.trim().isEmpty();
        if (sysActiveDot != null) sysActiveDot.setVisibility(hasSys ? View.VISIBLE : View.GONE);
        updateSendBtnVisual();
    }

    private void updateSendBtnVisual() {
        if (sendBtn == null) return;
        if (activeGenCancelled != null) {
            sendBtn.setBackground(circle(pal.accentBg, 0, 0));
            sendBtnIcon.setImageDrawable(Icons.of(Icons.Kind.STOP, pal.accentFg, dp(16)));
            sendBtn.setAlpha(1f);
        } else {
            boolean hasText = inputEdit != null && inputEdit.getText().toString().trim().length() > 0;
            sendBtn.setBackground(circle(hasText ? pal.accentBg : pal.surfaceChip, 0, 0));
            sendBtnIcon.setImageDrawable(Icons.of(Icons.Kind.ARROW_UP, hasText ? pal.accentFg : pal.textMuted, dp(18)));
            sendBtn.setAlpha(hasText ? 1f : 0.75f);
        }
    }

    private void refreshUiState() {
        if (topStatusDot == null) return;
        String tag = EngineService.shortModelLabel(currentDisplayModelPath());
        if (engineHealthy) {
            topStatusDot.setBackground(circle(pal.statusReady, 0, 0));
            topModelLabel.setText("Qwen4 · " + tag);
            welcomeScroll.setVisibility(View.GONE);
            chatScroll.setVisibility(View.VISIBLE);
            composerWrap.setVisibility(View.VISIBLE);
        } else if (engineStarting) {
            topStatusDot.setBackground(circle(pal.statusLoading, 0, 0));
            topModelLabel.setText("加载 " + tag + "…");
            boolean hasDraft = inputEdit != null && inputEdit.getText() != null
                    && inputEdit.getText().toString().trim().length() > 0;
            boolean showWelcome = store.active().messages.isEmpty() && !hasDraft;
            welcomeScroll.setVisibility(showWelcome ? View.VISIBLE : View.GONE);
            chatScroll.setVisibility(showWelcome ? View.GONE : View.VISIBLE);
            composerWrap.setVisibility(showWelcome ? View.GONE : View.VISIBLE);
            welcomeCtaBtn.setText("正在加载 " + tag + "…（点击取消）");
            welcomeCtaBtn.setBackground(pill(pal.surfacePill, pal.divider, dp(1), 99));
            welcomeCtaBtn.setTextColor(pal.textPrimary);
            welcomeSubHint.setVisibility(View.VISIBLE);
        } else {
            topStatusDot.setBackground(circle(pal.statusIdle, 0, 0));
            topModelLabel.setText("Qwen4 · " + tag);
            boolean hasDraft = inputEdit != null && inputEdit.getText() != null
                    && inputEdit.getText().toString().trim().length() > 0;
            boolean showWelcome = store.active().messages.isEmpty() && !hasDraft;
            welcomeScroll.setVisibility(showWelcome ? View.VISIBLE : View.GONE);
            chatScroll.setVisibility(showWelcome ? View.GONE : View.VISIBLE);
            composerWrap.setVisibility(showWelcome ? View.GONE : View.VISIBLE);
            welcomeCtaBtn.setText("启动本地引擎");
            welcomeCtaBtn.setBackground(pill(pal.accentBg, 0, 0, 99));
            welcomeCtaBtn.setTextColor(pal.accentFg);
            welcomeSubHint.setVisibility(View.GONE);
        }
        if (engineModalToggleBtn != null) {
            boolean active = engineHealthy || engineStarting;
            engineModalToggleBtn.setText(active ? "停止并释放内存" : "启动本地引擎");
            engineModalToggleBtn.setBackground(pill(active ? pal.danger : pal.accentBg, 0, 0, 99));
            engineModalToggleBtn.setTextColor(active ? Color.WHITE : pal.accentFg);
        }
        syncComposerControls();
    }

    // =========================================================================
    // CHAT FEED RENDERING & MESSAGE INTERACTIONS
    // =========================================================================
    private void renderFeed() {
        if (chatFeed == null) return;
        chatFeed.removeAllViews();
        ChatStore.Conversation conv = store.active();
        if (conv.messages.isEmpty()) {
            LinearLayout empty = new LinearLayout(this);
            empty.setOrientation(LinearLayout.VERTICAL);
            empty.setGravity(Gravity.CENTER);
            empty.setPadding(dp(8), dp(72), dp(8), dp(24));

            TextView q = new TextView(this);
            q.setText("有什么可以帮你的？");
            q.setTextColor(pal.textPrimary);
            q.setTextSize(23f);
            q.setTypeface(null, Typeface.BOLD);
            q.setGravity(Gravity.CENTER);
            empty.addView(q);

            TextView sub = new TextView(this);
            sub.setText("Qwen4-35B-A3B · 本地离线运行");
            sub.setTextColor(pal.textMuted);
            sub.setTextSize(13f);
            sub.setGravity(Gravity.CENTER);
            LinearLayout.LayoutParams sLp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            sLp.topMargin = dp(6);
            sLp.bottomMargin = dp(28);
            empty.addView(sub, sLp);

            for (int i = 0; i < STARTER_LABELS.length; i++) {
                final int idx = i;
                TextView chip = new TextView(this);
                chip.setText(STARTER_LABELS[i]);
                chip.setTextColor(pal.textPrimary);
                chip.setTextSize(14f);
                chip.setPadding(dp(16), dp(13), dp(16), dp(13));
                chip.setBackground(pill(pal.surfacePill, pal.divider, dp(1), 16));
                chip.setOnClickListener(v -> sendUserPrompt(STARTER_PROMPTS[idx]));
                LinearLayout.LayoutParams cLp = new LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                cLp.bottomMargin = dp(10);
                empty.addView(chip, cLp);
            }
            chatFeed.addView(empty, new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
            refreshUiState();
            return;
        }

        for (int i = 0; i < conv.messages.size(); i++) {
            chatFeed.addView(buildMessageView(conv.messages.get(i), i));
        }
        refreshUiState();
        scrollToBottom();
    }

    private View buildMessageView(final ChatStore.Message m, final int idx) {
        LinearLayout wrap = new LinearLayout(this);
        wrap.setOrientation(LinearLayout.VERTICAL);
        LinearLayout.LayoutParams wLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        wLp.bottomMargin = dp(18);
        wrap.setLayoutParams(wLp);

        if ("user".equals(m.role)) {
            wrap.setGravity(Gravity.END);
            TextView bub = new TextView(this);
            bub.setText(m.content);
            bub.setTextColor(pal.textPrimary);
            bub.setTextSize(15.5f);
            bub.setLineSpacing(dp(4), 1f);
            bub.setTextIsSelectable(true);
            bub.setPadding(dp(15), dp(10), dp(15), dp(10));
            bub.setBackground(pill(pal.surfacePill, 0, 0, 20));
            int maxW = (int) (getResources().getDisplayMetrics().widthPixels * 0.80f);
            bub.setMaxWidth(maxW);
            wrap.addView(bub, new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));

            LinearLayout acts = new LinearLayout(this);
            acts.setOrientation(LinearLayout.HORIZONTAL);
            acts.setGravity(Gravity.END | Gravity.CENTER_VERTICAL);
            LinearLayout.LayoutParams aLp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            aLp.topMargin = dp(4);
            acts.addView(makeActionIcon(Icons.Kind.EDIT, "编辑", () -> openEditPromptDialog(idx)));
            acts.addView(makeActionIcon(Icons.Kind.COPY, "复制", () -> copyText(m.content)));
            wrap.addView(acts, aLp);
        } else {
            // Borderless editorial AI response directly on canvas!
            NativeMarkdownView.AlertActions alerts = new NativeMarkdownView.AlertActions() {
                @Override public void onRetryLowerBudget() {
                    int nextB = ChatStore.lowerBudgetStep(store.settings.reasoningBudget);
                    store.settings.applyOfficialRecipe(nextB);
                    store.save();
                    syncComposerControls();
                    Toast.makeText(MainActivity.this,
                            "已切换至 思考·" + store.settings.budgetShortLabel() + "（" + store.settings.officialRecipeSummary() + "）",
                            Toast.LENGTH_SHORT).show();
                    regenerateFrom(idx);
                }
                @Override public void onRetrySame() { regenerateFrom(idx); }
                @Override public void onOpenParams() { openParamsSheet(); }
                @Override public void onNewChat() {
                    startNewChat();
                }
            };
            NativeMarkdownView md = new NativeMarkdownView(this, pal, this::copyText, alerts, this::openArtifactPreview);
            boolean isLive = m.id.equals(streamingMsgId);
            md.bind(m, isLive);
            if (isLive) {
                streamingMdView = md;
            }
            wrap.addView(md);

            if (!isLive) {
                LinearLayout footer = new LinearLayout(this);
                footer.setOrientation(LinearLayout.HORIZONTAL);
                footer.setGravity(Gravity.CENTER_VERTICAL);
                LinearLayout.LayoutParams fLp = new LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                fLp.topMargin = dp(6);

                footer.addView(makeActionIcon(Icons.Kind.COPY, "复制", () -> {
                    String clean = ChatStore.stripThink(m.content, m.thinkUsed);
                    copyText(clean.isEmpty() ? m.content : clean);
                }));
                footer.addView(makeActionIcon(Icons.Kind.REFRESH, "重试", () -> regenerateFrom(idx)));

                double displayAnsTps = (m.answerTps > 0.05) ? m.answerTps : m.tps;
                if (displayAnsTps > 0.05 || m.prefillTps > 1.0) {
                    TextView meta = new TextView(this);
                    StringBuilder mb = new StringBuilder();
                    if (displayAnsTps > 0.05) {
                        mb.append(m.thinkUsed ? "回答 " : "")
                          .append(String.format(Locale.US, "%.1f t/s", displayAnsTps));
                    }
                    int showToks = (m.answerToks > 0 && m.thinkUsed) ? m.answerToks : m.predN;
                    if (showToks > 0) {
                        if (mb.length() > 0) mb.append(" · ");
                        mb.append(showToks).append(" tok");
                    }
                    if (m.prefillTps > 1.0) {
                        if (mb.length() > 0) mb.append(" · ");
                        mb.append(String.format(Locale.US, "PF %.0f", m.prefillTps));
                    }
                    meta.setText(mb.toString());
                    meta.setTextColor(pal.textMuted);
                    meta.setTextSize(11f);
                    meta.setTypeface(Typeface.MONOSPACE);
                    meta.setSingleLine(true);
                    meta.setEllipsize(TextUtils.TruncateAt.END);
                    LinearLayout.LayoutParams mLp = new LinearLayout.LayoutParams(
                            0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
                    mLp.leftMargin = dp(6);
                    meta.setGravity(Gravity.END);
                    footer.addView(meta, mLp);
                }
                wrap.addView(footer, fLp);
            }
        }
        return wrap;
    }

    private LinearLayout makeActionIcon(Icons.Kind icon, String label, Runnable onClick) {
        LinearLayout btn = new LinearLayout(this);
        btn.setOrientation(LinearLayout.HORIZONTAL);
        btn.setGravity(Gravity.CENTER_VERTICAL);
        btn.setPadding(dp(4), dp(5), dp(6), dp(5));
        ImageView iv = new ImageView(this);
        iv.setImageDrawable(Icons.of(icon, pal.textMuted, dp(14)));
        LinearLayout.LayoutParams iLp = new LinearLayout.LayoutParams(dp(14), dp(14));
        iLp.rightMargin = dp(4);
        btn.addView(iv, iLp);
        TextView tv = new TextView(this);
        tv.setText(label);
        tv.setTextColor(pal.textMuted);
        tv.setTextSize(12f);
        btn.addView(tv);
        btn.setOnClickListener(v -> onClick.run());
        return btn;
    }

    private void scrollToBottom() {
        if (chatScroll == null || chatFeed == null) return;
        chatScroll.post(() -> {
            if (chatScroll == null || chatFeed == null) return;
            int maxScroll = Math.max(0, chatFeed.getHeight() - chatScroll.getHeight());
            chatScroll.scrollTo(0, maxScroll);
        });
    }

    // =========================================================================
    // SEND / STREAM / STOP / EDIT-RESEND / REGENERATE
    // =========================================================================
    private void startNewChat() {
        abortGeneration();
        if (inputEdit != null && inputEdit.getText().length() > 0) {
            inputEdit.setText("");
        }
        store.newChat();
        renderFeed();
    }

    private void onSendOrStop() {
        if (activeGenCancelled != null) {
            if (streamingMsg != null) streamingMsg.userStopped = true;
            abortGeneration();
            return;
        }
        String text = inputEdit.getText().toString().trim();
        if (text.isEmpty()) return;
        inputEdit.setText("");
        sendUserPrompt(text);
    }

    private void sendUserPrompt(String text) {
        if (!engineHealthy) {
            Toast.makeText(this, "请先启动本地引擎", Toast.LENGTH_SHORT).show();
            openEngineSheet();
            return;
        }
        ChatStore.Conversation conv = store.active();
        if (conv.messages.isEmpty()) {
            String clean = text.replaceAll("\\s+", " ").trim();
            conv.title = clean.length() > 24 ? clean.substring(0, 24) : clean;
        }
        conv.messages.add(new ChatStore.Message("user", text));
        conv.updatedAt = System.currentTimeMillis();
        store.save();
        renderFeed();
        startStreamingCompletion();
    }

    private void regenerateFrom(int idx) {
        abortGeneration();
        ChatStore.Conversation conv = store.active();
        if (idx < 0 || idx >= conv.messages.size()) return;
        int cut = idx;
        while (cut > 0 && !"user".equals(conv.messages.get(cut).role)) cut--;
        if (!"user".equals(conv.messages.get(cut).role)) return;
        while (conv.messages.size() > cut + 1) conv.messages.remove(conv.messages.size() - 1);
        conv.updatedAt = System.currentTimeMillis();
        store.save();
        renderFeed();
        startStreamingCompletion();
    }

    private void openEditPromptDialog(final int idx) {
        ChatStore.Conversation conv = store.active();
        if (idx < 0 || idx >= conv.messages.size()) return;
        final ChatStore.Message msg = conv.messages.get(idx);
        showTextInputDialog("编辑并重新发送", msg.content, true, newText -> {
            String nv = newText.trim();
            if (nv.isEmpty()) return;
            abortGeneration();
            while (conv.messages.size() > idx + 1) conv.messages.remove(conv.messages.size() - 1);
            msg.content = nv;
            if (idx == 0) {
                String clean = nv.replaceAll("\\s+", " ").trim();
                conv.title = clean.length() > 24 ? clean.substring(0, 24) : clean;
            }
            conv.updatedAt = System.currentTimeMillis();
            store.save();
            renderFeed();
            startStreamingCompletion();
        });
    }

    private void startStreamingCompletion() {
        final IBinder svc = engineBinder;
        if (!engineHealthy || svc == null) {
            Toast.makeText(this, "引擎未就绪", Toast.LENGTH_SHORT).show();
            return;
        }
        abortGeneration();

        final ChatStore.Conversation conv = store.active();
        final List<ChatStore.Message> reqHistory = new ArrayList<>(conv.messages);

        final ChatStore.Message am = new ChatStore.Message("assistant", "");
        am.budget = store.settings.reasoningBudget;
        am.thinkUsed = (am.budget != 0);
        am.inPrefill = true;
        am.prefillStartMs = System.currentTimeMillis();
        conv.messages.add(am);

        streamingMsgId = am.id;
        streamingMsg = am;
        streamingMdView = null;
        autoScrollPinned = true;
        renderFeed();

        final AtomicBoolean cancelled = new AtomicBoolean(false);
        activeGenCancelled = cancelled;
        updateSendBtnVisual();
        handler.removeCallbacks(prefillTickTask);
        handler.postDelayed(prefillTickTask, 100L);

        final long[] tStart = {0L};
        final long[] ansStart = {0L};
        final int[] totalDeltaChunks = {0};
        final boolean[] thinkEnded = {!am.thinkUsed};
        final StringBuilder acc = new StringBuilder();

        // Direct Binder callback (ZERO HTTP/JSON per token, raw UTF-8 byte[] -> 100% Emoji safe!)
        final Binder clientCb = new Binder() {
            @Override
            protected boolean onTransact(int code, Parcel data, Parcel reply, int flags) {
                if (code == EngineService.CB_PREFILL) {
                    data.enforceInterface(EngineService.CB_DESC);
                    int done = data.readInt();
                    int total = data.readInt();
                    double elapsedMs = data.readDouble();
                    double ppS = data.readDouble();
                    if (cancelled.get()) return true;
                    am.prefillDone = done;
                    am.prefillTotal = total;
                    am.prefillSec = elapsedMs / 1000.0;
                    if (ppS > 0.1) am.prefillTps = ppS;
                    am.inPrefill = (done < total);
                    scheduleLiveStreamUi();
                    return true;
                }
                if (code == EngineService.CB_DELTA) {
                    data.enforceInterface(EngineService.CB_DESC);
                    byte[] bytes = data.createByteArray();
                    if (cancelled.get() || bytes == null || bytes.length == 0) return true;
                    String piece = new String(bytes, StandardCharsets.UTF_8);
                    long now = System.currentTimeMillis();
                    if (am.inPrefill) am.inPrefill = false;
                    if (tStart[0] == 0L) tStart[0] = now;
                    synchronized (acc) {
                        acc.append(piece);
                        totalDeltaChunks[0]++;
                        String snapshot = acc.toString();
                        String[] sp = ChatStore.splitThink(snapshot, am.thinkUsed);
                        boolean stillThinking = "1".equals(sp[0]) && "0".equals(sp[1]);
                        if (stillThinking) {
                            thinkEnded[0] = false;
                            am.thinkToks++;
                            am.thinkSec = (now - tStart[0]) / 1000.0;
                        } else {
                            if (am.thinkUsed && !thinkEnded[0]) {
                                thinkEnded[0] = true;
                                am.thinkSec = (now - tStart[0]) / 1000.0;
                            }
                            if (!sp[3].isEmpty()) {
                                if (ansStart[0] == 0L) ansStart[0] = now;
                                am.answerToks++;
                                double aSec = (now - ansStart[0]) / 1000.0;
                                am.answerSec = aSec;
                                if (aSec > 0.08 && am.answerToks > 1) {
                                    am.answerTps = (am.answerToks - 1) / aSec;
                                }
                            }
                        }
                        double totalSec = (now - tStart[0]) / 1000.0;
                        if (totalSec > 0.08 && totalDeltaChunks[0] > 1) {
                            am.tps = (totalDeltaChunks[0] - 1) / totalSec;
                        }
                        am.content = snapshot;
                    }
                    scheduleLiveStreamUi();
                    return true;
                }
                if (code == EngineService.CB_TIMINGS) {
                    data.enforceInterface(EngineService.CB_DESC);
                    double engTps = data.readDouble();
                    double engPp  = data.readDouble();
                    int engPredN  = data.readInt();
                    int rToks     = data.readInt();
                    int sFlags    = data.readInt();
                    if (reply != null) reply.writeNoException();
                    synchronized (acc) {
                        if (engTps > 0.05) am.tps = engTps;
                        if (engPp > 0.1) am.prefillTps = engPp;
                        if (engPredN > 0) am.predN = engPredN;
                        if (rToks > 0) am.thinkToks = rToks;
                        am.stopFlags |= sFlags;
                        am.thinkForced = (sFlags & ChatStore.FLAG_THINK_FORCED) != 0;
                        int exactAnsToks = Math.max(0, engPredN - rToks);
                        if (exactAnsToks > 0) {
                            am.answerToks = exactAnsToks;
                            if (am.answerSec > 0.08 && exactAnsToks > 1) {
                                am.answerTps = (exactAnsToks - 1) / am.answerSec;
                            } else if (engTps > 0.05) {
                                am.answerTps = engTps;
                            }
                        }
                    }
                    return true;
                }
                if (code == EngineService.CB_DONE) {
                    data.enforceInterface(EngineService.CB_DESC);
                    if (reply != null) reply.writeNoException();
                    handler.post(() -> finishStreaming(cancelled, conv));
                    return true;
                }
                if (code == EngineService.CB_ERROR) {
                    data.enforceInterface(EngineService.CB_DESC);
                    byte[] eb = data.createByteArray();
                    final String msg = eb != null ? new String(eb, StandardCharsets.UTF_8) : "推理异常";
                    handler.post(() -> {
                        if (activeGenCancelled == cancelled) {
                            if (am.content.isEmpty()) am.content = "[推理失败: " + msg + "]";
                            else am.content += "\n\n[推理中断: " + msg + "]";
                            finishStreaming(cancelled, conv);
                        }
                    });
                    return true;
                }
                return false;
            }
        };

        // Pack messages (including optional System Prompt) directly into Binder Parcel
        new Thread(() -> {
            Parcel data = Parcel.obtain();
            Parcel reply = Parcel.obtain();
            try {
                List<byte[]> roleBytes = new ArrayList<>();
                List<byte[]> contentBytes = new ArrayList<>();
                if (store.settings.systemPrompt != null && !store.settings.systemPrompt.trim().isEmpty()) {
                    roleBytes.add("system".getBytes(StandardCharsets.UTF_8));
                    contentBytes.add(store.settings.systemPrompt.trim().getBytes(StandardCharsets.UTF_8));
                }
                for (ChatStore.Message m : reqHistory) {
                    if ("user".equals(m.role)) {
                        roleBytes.add("user".getBytes(StandardCharsets.UTF_8));
                        contentBytes.add(m.content.getBytes(StandardCharsets.UTF_8));
                    } else if ("assistant".equals(m.role)) {
                        String clean = ChatStore.stripThink(m.content, m.thinkUsed);
                        if (!clean.isEmpty()) {
                            roleBytes.add("assistant".getBytes(StandardCharsets.UTF_8));
                            contentBytes.add(clean.getBytes(StandardCharsets.UTF_8));
                        }
                    }
                }

                data.writeInterfaceToken(EngineService.IPC_DESC);
                data.writeInt(roleBytes.size());
                for (int i = 0; i < roleBytes.size(); i++) {
                    data.writeByteArray(roleBytes.get(i));
                    data.writeByteArray(contentBytes.get(i));
                }
                data.writeFloat(store.settings.temperature);
                data.writeFloat(store.settings.topP);
                data.writeInt(store.settings.topK);
                data.writeFloat(store.settings.minP);
                data.writeFloat(store.settings.presencePenalty);
                data.writeFloat(store.settings.frequencyPenalty);
                data.writeFloat(store.settings.repeatPenalty);
                data.writeFloat(store.settings.dryMultiplier);
                data.writeInt(store.settings.maxTokens);
                data.writeInt(store.settings.reasoningBudget);
                data.writeStrongBinder(clientCb);
                svc.transact(EngineService.TX_GENERATE, data, reply, 0);
                reply.readException();
            } catch (Throwable t) {
                handler.post(() -> {
                    if (activeGenCancelled == cancelled) {
                        am.content = "[IPC 通信异常: " + t.getMessage() + "]";
                        finishStreaming(cancelled, conv);
                    }
                });
            } finally {
                data.recycle();
                reply.recycle();
            }
        }, "Qwen4IpcSend").start();
    }

    private void scheduleLiveStreamUi() {
        if (streamFrameScheduled) return;
        handler.post(() -> {
            if (activeGenCancelled == null || streamFrameScheduled) return;
            streamFrameScheduled = true;
            Choreographer.getInstance().postFrameCallback(streamFrameCb);
        });
    }

    private void finishStreaming(AtomicBoolean token, ChatStore.Conversation conv) {
        if (activeGenCancelled != token) return;
        handler.removeCallbacks(prefillTickTask);
        if (streamingMsg != null) streamingMsg.inPrefill = false;
        if (streamFrameScheduled) {
            Choreographer.getInstance().removeFrameCallback(streamFrameCb);
            streamFrameScheduled = false;
        }
        activeGenCancelled = null;
        streamingMsgId = null;
        streamingMdView = null;
        streamingMsg = null;
        conv.updatedAt = System.currentTimeMillis();
        store.save();
        renderFeed();
        updateSendBtnVisual();
    }

    private void abortGeneration() {
        final IBinder svc = engineBinder;
        if (svc != null && activeGenCancelled != null) {
            new Thread(() -> {
                Parcel d = Parcel.obtain();
                Parcel r = Parcel.obtain();
                try {
                    d.writeInterfaceToken(EngineService.IPC_DESC);
                    svc.transact(EngineService.TX_ABORT, d, r, 0);
                } catch (Throwable ignored) {
                } finally {
                    d.recycle();
                    r.recycle();
                }
            }, "Qwen4AbortIpc").start();
        }
        abortGenerationLocalOnly();
    }

    private void abortGenerationLocalOnly() {
        handler.removeCallbacks(prefillTickTask);
        if (streamingMsg != null) streamingMsg.inPrefill = false;
        if (activeGenCancelled != null) {
            activeGenCancelled.set(true);
            activeGenCancelled = null;
        }
        if (streamFrameScheduled) {
            Choreographer.getInstance().removeFrameCallback(streamFrameCb);
            streamFrameScheduled = false;
        }
        if (streamingMsgId != null) {
            streamingMsgId = null;
            streamingMdView = null;
            streamingMsg = null;
            store.save();
            renderFeed();
        }
        updateSendBtnVisual();
    }

    // =========================================================================
    // MINIMALIST IN-WINDOW SHEETS, DRAWER & CENTERED MODAL (120HZ SPRING + BEZIER)
    // =========================================================================
    private void openBottomSheet(View content, boolean replaceInPlace) {
        if (drawerOpen) closeHistoryDrawer(null);
        if (modalOpen) closeCenterModal(null);
        hideKeyboard();

        if (!replaceInPlace) {
            clearEngineSheetRefs();
        }
        bottomContentSlot.removeAllViews();
        bottomContentSlot.addView(content, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        if (bottomSheetOpen && replaceInPlace) {
            return;
        }

        bottomSheetOpen = true;
        sheetPhysics.cancel();
        bottomScrim.setVisibility(View.VISIBLE);
        bottomSheetHost.setVisibility(View.VISIBLE);

        int screenW = getResources().getDisplayMetrics().widthPixels;
        int maxH = (int) (getResources().getDisplayMetrics().heightPixels * 0.84f);
        bottomSheetHost.measure(
                View.MeasureSpec.makeMeasureSpec(screenW, View.MeasureSpec.EXACTLY),
                View.MeasureSpec.makeMeasureSpec(maxH, View.MeasureSpec.AT_MOST)
        );
        int startY = Math.max(dp(260), bottomSheetHost.getMeasuredHeight());
        bottomSheetHost.setAlpha(1f);
        applyBottomSheetOffset(startY);

        sheetPhysics.animateBezier(startY, 0f, 290L, CURVE_ENTER, this::applyBottomSheetOffset, null);
    }

    private void closeBottomSheet(final Runnable afterClose) {
        closeBottomSheetWithVelocity(0f, afterClose);
    }

    private void closeBottomSheetWithVelocity(float velocityY, final Runnable afterClose) {
        if (!bottomSheetOpen && !sheetPhysics.isRunning()) {
            if (afterClose != null) afterClose.run();
            return;
        }
        hideKeyboard();
        bottomSheetOpen = false;
        sheetPhysics.cancel();

        int h = bottomSheetHost.getHeight();
        if (h <= 0) h = bottomSheetHost.getMeasuredHeight();
        int endY = Math.max(dp(260), h);
        float curY = bottomSheetHost.getTranslationY();

        Runnable onFinish = () -> {
            if (!bottomSheetOpen) {
                bottomScrim.setVisibility(View.GONE);
                bottomSheetHost.setVisibility(View.GONE);
                bottomContentSlot.removeAllViews();
                clearEngineSheetRefs();
            }
            if (afterClose != null) afterClose.run();
        };

        if (Math.abs(velocityY) > 1f || curY > 1f) {
            // Inherit exact finger velocity via critically-damped spring off bottom edge
            sheetPhysics.animateSpring(curY, endY + dp(28), velocityY, 18.0f, 0f, endY,
                    false, true, this::applyBottomSheetOffset, onFinish);
        } else {
            // Tap / button / Back dismissal: responsive iOS/Material exit Bezier curve
            sheetPhysics.animateBezier(curY, endY, 250L, CURVE_EXIT, this::applyBottomSheetOffset, onFinish);
        }
    }

    private void openCenterModal(View content) {
        modalOpen = true;
        modalScrim.animate().cancel();
        modalHost.animate().cancel();
        modalHost.removeAllViews();
        modalHost.addView(content, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        modalScrim.setVisibility(View.VISIBLE);
        modalHost.setVisibility(View.VISIBLE);
        modalScrim.setAlpha(0f);
        modalHost.setAlpha(0f);
        modalHost.setScaleX(0.94f);
        modalHost.setScaleY(0.94f);
        modalScrim.animate().alpha(0.50f).setDuration(190).setInterpolator(CURVE_ENTER).start();
        modalHost.animate().alpha(1f).scaleX(1f).scaleY(1f).setDuration(190)
                .setInterpolator(CURVE_ENTER).start();
    }

    private void closeCenterModal(final Runnable afterClose) {
        if (!modalOpen) {
            if (afterClose != null) afterClose.run();
            return;
        }
        hideKeyboard();
        modalOpen = false;
        modalScrim.animate().cancel();
        modalHost.animate().cancel();
        modalScrim.animate().alpha(0f).setDuration(170).setInterpolator(CURVE_EXIT).start();
        modalHost.animate().alpha(0f).scaleX(0.94f).scaleY(0.94f).setDuration(170)
                .setInterpolator(CURVE_EXIT)
                .withEndAction(() -> {
                    if (!modalOpen) {
                        modalScrim.setVisibility(View.GONE);
                        modalHost.setVisibility(View.GONE);
                        modalHost.removeAllViews();
                    }
                    if (afterClose != null) afterClose.run();
                }).start();
    }

    // 1. In-Window Left Slide-Out Multi-Conversation History Drawer (120Hz velocity-inheriting!)
    private void openHistoryDrawer() {
        if (bottomSheetOpen) closeBottomSheet(null);
        if (modalOpen) closeCenterModal(null);
        hideKeyboard();
        populateHistoryDrawer();
        if (drawerOpen) return;
        drawerOpen = true;
        drawerPhysics.cancel();
        drawerScrim.setVisibility(View.VISIBLE);
        drawerPanel.setVisibility(View.VISIBLE);
        applyDrawerOffset(-drawerWidthPx);
        drawerPhysics.animateBezier(-drawerWidthPx, 0f, 280L, CURVE_ENTER, this::applyDrawerOffset, null);
    }

    private void closeHistoryDrawer(final Runnable afterClose) {
        closeHistoryDrawerWithVelocity(0f, afterClose);
    }

    private void closeHistoryDrawerWithVelocity(float velocityX, final Runnable afterClose) {
        if (!drawerOpen && !drawerPhysics.isRunning()) {
            if (afterClose != null) afterClose.run();
            return;
        }
        drawerOpen = false;
        drawerPhysics.cancel();
        float curX = drawerPanel.getTranslationX();

        Runnable onFinish = () -> {
            if (!drawerOpen) {
                drawerScrim.setVisibility(View.GONE);
                drawerPanel.setVisibility(View.GONE);
            }
            if (afterClose != null) afterClose.run();
        };

        if (Math.abs(velocityX) > 1f || curX < -1f) {
            // Inherit exact finger velocity via critically-damped spring off left edge
            drawerPhysics.animateSpring(curX, -drawerWidthPx - dp(28), velocityX, 18.0f,
                    -drawerWidthPx, 0f, true, false, this::applyDrawerOffset, onFinish);
        } else {
            // Tap / Back dismissal: responsive iOS/Material exit Bezier curve
            drawerPhysics.animateBezier(curX, -drawerWidthPx, 240L, CURVE_EXIT, this::applyDrawerOffset, onFinish);
        }
    }

    private void populateHistoryDrawer() {
        if (drawerPanel == null) return;
        drawerPanel.removeAllViews();

        LinearLayout hdr = new LinearLayout(this);
        hdr.setOrientation(LinearLayout.HORIZONTAL);
        hdr.setGravity(Gravity.CENTER_VERTICAL);
        TextView ttl = new TextView(this);
        ttl.setText("历史对话");
        ttl.setTextColor(pal.textPrimary);
        ttl.setTextSize(17f);
        ttl.setTypeface(null, Typeface.BOLD);
        hdr.addView(ttl, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        // Theme cycle button (自动 / 浅色 / 深色)
        String[] themeNames = {"自动", "浅色", "深色"};
        TextView thBtn = new TextView(this);
        thBtn.setText(themeNames[store.settings.themeMode % 3]);
        thBtn.setTextColor(pal.textSecondary);
        thBtn.setTextSize(12.5f);
        thBtn.setPadding(dp(10), dp(5), dp(10), dp(5));
        thBtn.setBackground(pill(pal.surfacePill, pal.divider, dp(1), 99));
        thBtn.setOnClickListener(v -> {
            store.settings.themeMode = (store.settings.themeMode + 1) % 3;
            store.save();
            closeHistoryDrawer(this::rebuildForTheme);
        });
        hdr.addView(thBtn);
        drawerPanel.addView(hdr);

        TextView newBtn = new TextView(this);
        newBtn.setText("＋ 新建对话");
        newBtn.setTextColor(pal.accentFg);
        newBtn.setTextSize(14f);
        newBtn.setTypeface(null, Typeface.BOLD);
        newBtn.setGravity(Gravity.CENTER);
        newBtn.setPadding(0, dp(11), 0, dp(11));
        newBtn.setBackground(pill(pal.accentBg, 0, 0, 99));
        newBtn.setOnClickListener(v -> closeHistoryDrawer(this::startNewChat));
        LinearLayout.LayoutParams nbLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        nbLp.topMargin = dp(14);
        nbLp.bottomMargin = dp(12);
        drawerPanel.addView(newBtn, nbLp);

        ScrollView listScroll = new ScrollView(this);
        listScroll.setVerticalScrollBarEnabled(false);
        LinearLayout listCol = new LinearLayout(this);
        listCol.setOrientation(LinearLayout.VERTICAL);

        for (final ChatStore.Conversation c : store.sortedChats()) {
            boolean isAct = c.id.equals(store.activeId);
            LinearLayout row = new LinearLayout(this);
            row.setOrientation(LinearLayout.HORIZONTAL);
            row.setGravity(Gravity.CENTER_VERTICAL);
            row.setPadding(dp(12), dp(10), dp(8), dp(10));
            row.setBackground(pill(isAct ? pal.surfacePill : Color.TRANSPARENT,
                    isAct ? pal.divider : Color.TRANSPARENT, isAct ? dp(1) : 0, 12));

            LinearLayout info = new LinearLayout(this);
            info.setOrientation(LinearLayout.VERTICAL);
            TextView name = new TextView(this);
            name.setText(c.title);
            name.setTextColor(pal.textPrimary);
            name.setTextSize(14f);
            name.setTypeface(null, isAct ? Typeface.BOLD : Typeface.NORMAL);
            name.setSingleLine(true);
            name.setEllipsize(TextUtils.TruncateAt.END);
            info.addView(name);

            TextView meta = new TextView(this);
            meta.setText(ChatStore.formatRelativeTime(c.updatedAt) + " · " + c.messages.size() + " 条");
            meta.setTextColor(pal.textMuted);
            meta.setTextSize(11.5f);
            info.addView(meta);
            row.addView(info, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

            row.setOnClickListener(v -> closeHistoryDrawer(() -> {
                if (!c.id.equals(store.activeId)) {
                    abortGeneration();
                    store.activeId = c.id;
                    store.save();
                    renderFeed();
                }
            }));

            ImageView rnBtn = new ImageView(this);
            rnBtn.setImageDrawable(Icons.of(Icons.Kind.EDIT, pal.textSecondary, dp(16)));
            rnBtn.setPadding(dp(7), dp(7), dp(7), dp(7));
            rnBtn.setOnClickListener(v -> showTextInputDialog("重命名对话", c.title, false, nv -> {
                String nt = nv.trim();
                if (!nt.isEmpty()) {
                    c.title = nt;
                    c.updatedAt = System.currentTimeMillis();
                    store.save();
                    populateHistoryDrawer();
                }
            }));
            row.addView(rnBtn, new LinearLayout.LayoutParams(dp(30), dp(30)));

            ImageView dlBtn = new ImageView(this);
            dlBtn.setImageDrawable(Icons.of(Icons.Kind.TRASH, pal.textMuted, dp(16)));
            dlBtn.setPadding(dp(7), dp(7), dp(7), dp(7));
            dlBtn.setOnClickListener(v -> {
                if (c.id.equals(store.activeId)) abortGeneration();
                store.deleteChat(c.id);
                renderFeed();
                populateHistoryDrawer();
            });
            row.addView(dlBtn, new LinearLayout.LayoutParams(dp(30), dp(30)));

            LinearLayout.LayoutParams rLp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            rLp.bottomMargin = dp(4);
            listCol.addView(row, rLp);
        }
        listScroll.addView(listCol);
        drawerPanel.addView(listScroll, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        // Footer Export Buttons (Markdown / JSON)
        View div = new View(this);
        div.setBackgroundColor(pal.divider);
        LinearLayout.LayoutParams dvLp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1));
        dvLp.topMargin = dp(8);
        dvLp.bottomMargin = dp(10);
        drawerPanel.addView(div, dvLp);

        LinearLayout ftr = new LinearLayout(this);
        ftr.setOrientation(LinearLayout.HORIZONTAL);
        TextView expMd = makeOutlinePillBtn("导出 Markdown");
        expMd.setOnClickListener(v -> exportCurrent(false));
        LinearLayout.LayoutParams e1 = new LinearLayout.LayoutParams(0, dp(38), 1f);
        e1.rightMargin = dp(8);
        ftr.addView(expMd, e1);

        TextView expJs = makeOutlinePillBtn("导出 JSON");
        expJs.setOnClickListener(v -> exportCurrent(true));
        ftr.addView(expJs, new LinearLayout.LayoutParams(0, dp(38), 1f));
        drawerPanel.addView(ftr);
    }

    private void exportCurrent(boolean asJson) {
        try {
            File f = store.exportConversation(this, store.active(), asJson);
            Toast.makeText(this, "已导出: Documents/" + f.getName(), Toast.LENGTH_LONG).show();
        } catch (Throwable t) {
            Toast.makeText(this, "导出失败: " + t.getMessage(), Toast.LENGTH_SHORT).show();
        }
    }

    // 2. Engine Control, Presets, RAM & Logs Sheet (triggered by top centered Qwen4 pill)
    private void openEngineSheet() {
        openEngineSheet(false);
    }

    private boolean isEngineProcessRunning() {
        try {
            ActivityManager am = (ActivityManager) getSystemService(ACTIVITY_SERVICE);
            if (am == null) return false;
            String target = getPackageName() + ":engine";
            List<ActivityManager.RunningAppProcessInfo> procs = am.getRunningAppProcesses();
            if (procs != null) {
                for (ActivityManager.RunningAppProcessInfo p : procs) {
                    if (target.equals(p.processName)) return true;
                }
            }
        } catch (Throwable ignored) {}
        return false;
    }

    private void switchToModelAndPreset(String newModelPath, int newPresetIdx) {
        saveSelectedModel(newModelPath);
        savePreset(newPresetIdx);
        if (!new File(newModelPath).exists()) {
            Toast.makeText(this, "未找到模型文件: " + newModelPath, Toast.LENGTH_LONG).show();
            return;
        }
        Toast.makeText(this, "正在卸载旧模型并切换至 " + EngineService.shortModelLabel(newModelPath) + "…", Toast.LENGTH_SHORT).show();
        abortGeneration();
        dispatchEngineStartOrSwitch(EngineService.ACTION_SWITCH, PRESET_KEYS[newPresetIdx], Integer.MIN_VALUE, newModelPath);
    }

    private void openEngineSheet(boolean replaceInPlace) {
        ScrollView sv = new ScrollView(this);
        sv.setVerticalScrollBarEnabled(false);

        LinearLayout sheet = new LinearLayout(this);
        sheet.setOrientation(LinearLayout.VERTICAL);
        sheet.setPadding(dp(18), dp(6), dp(18), dp(22));

        // Header
        LinearLayout hdr = new LinearLayout(this);
        hdr.setOrientation(LinearLayout.HORIZONTAL);
        hdr.setGravity(Gravity.CENTER_VERTICAL);
        TextView ttl = new TextView(this);
        ttl.setText("Qwen4 本地引擎与模型");
        ttl.setTextColor(pal.textPrimary);
        ttl.setTextSize(16.5f);
        ttl.setTypeface(null, Typeface.BOLD);
        hdr.addView(ttl, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        engineModalRamText = new TextView(this);
        engineModalRamText.setText(String.format(Locale.US, "可用内存 %.1f GB", lastAvailGb));
        engineModalRamText.setTextColor(pal.textSecondary);
        engineModalRamText.setTextSize(12.5f);
        engineModalRamText.setTypeface(Typeface.MONOSPACE);
        hdr.addView(engineModalRamText);
        sheet.addView(hdr);

        // Start/Stop primary pill
        engineModalToggleBtn = new TextView(this);
        engineModalToggleBtn.setTextSize(15f);
        engineModalToggleBtn.setTypeface(null, Typeface.BOLD);
        engineModalToggleBtn.setGravity(Gravity.CENTER);
        boolean active = engineHealthy || engineStarting;
        engineModalToggleBtn.setText(active ? "停止并释放内存" : "启动本地引擎");
        engineModalToggleBtn.setBackground(pill(active ? pal.danger : pal.accentBg, 0, 0, 99));
        engineModalToggleBtn.setTextColor(active ? Color.WHITE : pal.accentFg);
        engineModalToggleBtn.setOnClickListener(v -> {
            if (engineHealthy || engineStarting) {
                stopEngine();
            } else {
                startEngineFromUi();
            }
            closeBottomSheet(null);
        });
        LinearLayout.LayoutParams tbLp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(44));
        tbLp.topMargin = dp(12);
        tbLp.bottomMargin = dp(14);
        sheet.addView(engineModalToggleBtn, tbLp);

        // Local Model Switcher (/sdcard/Models/Qwen4/*.q4hex)
        TextView mLbl = new TextView(this);
        mLbl.setText("模型权重（点击即时切换 · 共享 20.5B Engram）");
        mLbl.setTextColor(pal.textMuted);
        mLbl.setTextSize(12f);
        mLbl.setTypeface(null, Typeface.BOLD);
        LinearLayout.LayoutParams mlLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        mlLp.bottomMargin = dp(8);
        sheet.addView(mLbl, mlLp);

        List<ModelEntry> models = scanLocalModels();
        if (models.isEmpty()) {
            TextView noM = new TextView(this);
            noM.setText(hasStoragePerm() ? "未在 /sdcard/Models/Qwen4/ 找到 .q4hex 模型" : "请先授予文件访问权限以扫描模型");
            noM.setTextColor(pal.textSecondary);
            noM.setTextSize(12.5f);
            noM.setPadding(dp(12), dp(10), dp(12), dp(10));
            noM.setBackground(pill(pal.surfacePill, pal.divider, dp(1), 12));
            LinearLayout.LayoutParams nmLp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            nmLp.bottomMargin = dp(10);
            sheet.addView(noM, nmLp);
        } else {
            for (final ModelEntry me : models) {
                boolean isSel = me.path.equals(selectedModelPath);
                boolean isRun = (engineHealthy || engineStarting) && me.path.equals(runningModelPath);
                LinearLayout card = new LinearLayout(this);
                card.setOrientation(LinearLayout.HORIZONTAL);
                card.setGravity(Gravity.CENTER_VERTICAL);
                card.setPadding(dp(13), dp(10), dp(13), dp(10));
                card.setBackground(pill(pal.surfacePill, isSel ? pal.textPrimary : pal.divider, dp(isSel ? 2 : 1), 14));

                LinearLayout txts = new LinearLayout(this);
                txts.setOrientation(LinearLayout.VERTICAL);

                LinearLayout row1 = new LinearLayout(this);
                row1.setOrientation(LinearLayout.HORIZONTAL);
                row1.setGravity(Gravity.CENTER_VERTICAL);
                TextView t1 = new TextView(this);
                t1.setText(me.title);
                t1.setTextColor(pal.textPrimary);
                t1.setTextSize(13.5f);
                t1.setTypeface(null, Typeface.BOLD);
                row1.addView(t1);

                TextView sz = new TextView(this);
                sz.setText("  " + me.sizeLabel);
                sz.setTextColor(pal.textMuted);
                sz.setTextSize(11.5f);
                sz.setTypeface(Typeface.MONOSPACE);
                row1.addView(sz);

                if (isRun) {
                    TextView badge = new TextView(this);
                    badge.setText(engineHealthy ? "运行中" : "加载中");
                    badge.setTextColor(Color.WHITE);
                    badge.setTextSize(10f);
                    badge.setTypeface(null, Typeface.BOLD);
                    badge.setPadding(dp(6), dp(2), dp(6), dp(2));
                    badge.setBackground(pill(engineHealthy ? pal.statusReady : pal.statusLoading, 0, 0, 99));
                    LinearLayout.LayoutParams bLp = new LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                    bLp.leftMargin = dp(6);
                    row1.addView(badge, bLp);
                }
                txts.addView(row1);

                TextView t2 = new TextView(this);
                t2.setText(me.desc);
                t2.setTextColor(pal.textSecondary);
                t2.setTextSize(11.5f);
                txts.addView(t2);
                card.addView(txts, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

                if (isSel) {
                    ImageView ck = new ImageView(this);
                    ck.setImageDrawable(Icons.of(Icons.Kind.CHECK, pal.textPrimary, dp(18)));
                    card.addView(ck, new LinearLayout.LayoutParams(dp(18), dp(18)));
                }
                card.setOnClickListener(v -> {
                    boolean needSwitch = (engineHealthy || engineStarting) && !me.path.equals(runningModelPath);
                    if (needSwitch) {
                        switchToModelAndPreset(me.path, selectedPresetIdx);
                        closeBottomSheet(null);
                    } else {
                        saveSelectedModel(me.path);
                        refreshUiState();
                        openEngineSheet(true);
                    }
                });
                LinearLayout.LayoutParams mcLp = new LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                mcLp.bottomMargin = dp(7);
                sheet.addView(card, mcLp);
            }
        }

        // Preset cards
        TextView pLbl = new TextView(this);
        pLbl.setText("推理加速预设");
        pLbl.setTextColor(pal.textMuted);
        pLbl.setTextSize(12f);
        pLbl.setTypeface(null, Typeface.BOLD);
        LinearLayout.LayoutParams plLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        plLp.topMargin = dp(5);
        plLp.bottomMargin = dp(8);
        sheet.addView(pLbl, plLp);

        for (int i = 0; i < PRESET_KEYS.length; i++) {
            final int idx = i;
            boolean sel = (idx == selectedPresetIdx);
            LinearLayout card = new LinearLayout(this);
            card.setOrientation(LinearLayout.HORIZONTAL);
            card.setGravity(Gravity.CENTER_VERTICAL);
            card.setPadding(dp(14), dp(10), dp(14), dp(10));
            card.setBackground(pill(pal.surfacePill, sel ? pal.textPrimary : pal.divider, dp(1), 14));

            LinearLayout txts = new LinearLayout(this);
            txts.setOrientation(LinearLayout.VERTICAL);
            TextView t1 = new TextView(this);
            t1.setText(PRESET_TITLES[i]);
            t1.setTextColor(pal.textPrimary);
            t1.setTextSize(14f);
            t1.setTypeface(null, Typeface.BOLD);
            TextView t2 = new TextView(this);
            t2.setText(PRESET_SUBS[i]);
            t2.setTextColor(pal.textSecondary);
            t2.setTextSize(12f);
            txts.addView(t1);
            txts.addView(t2);
            card.addView(txts, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

            if (sel) {
                ImageView ck = new ImageView(this);
                ck.setImageDrawable(Icons.of(Icons.Kind.CHECK, pal.textPrimary, dp(18)));
                card.addView(ck, new LinearLayout.LayoutParams(dp(18), dp(18)));
            }
            card.setOnClickListener(v -> {
                savePreset(idx);
                if (engineHealthy || engineStarting) {
                    Toast.makeText(this, "已切换预设，重启引擎后生效", Toast.LENGTH_SHORT).show();
                }
                openEngineSheet(true);
            });
            LinearLayout.LayoutParams cLp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            cLp.bottomMargin = dp(8);
            sheet.addView(card, cLp);
        }

        // Engine logs header + viewer
        LinearLayout lHdr = new LinearLayout(this);
        lHdr.setOrientation(LinearLayout.HORIZONTAL);
        lHdr.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams lhLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lhLp.topMargin = dp(8);
        lhLp.bottomMargin = dp(6);

        TextView lt = new TextView(this);
        lt.setText("运行日志 · 原生 Binder 直连 · 800MB OOM 保护");
        lt.setTextColor(pal.textMuted);
        lt.setTextSize(11.5f);
        lHdr.addView(lt, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView cpLog = new TextView(this);
        cpLog.setText("复制");
        cpLog.setTextColor(pal.textSecondary);
        cpLog.setTextSize(12f);
        cpLog.setPadding(dp(10), dp(4), dp(10), dp(4));
        cpLog.setBackground(pill(pal.surfacePill, pal.divider, dp(1), 99));
        cpLog.setOnClickListener(v -> copyText(engineModalLogView != null ? engineModalLogView.getText().toString() : ""));
        lHdr.addView(cpLog);
        sheet.addView(lHdr, lhLp);

        ScrollView lSv = new ScrollView(this);
        lSv.setBackground(pill(pal.surfaceCode, pal.divider, dp(1), 12));
        engineModalLogView = new TextView(this);
        engineModalLogView.setTextColor(pal.textSecondary);
        engineModalLogView.setTextSize(10.5f);
        engineModalLogView.setTypeface(Typeface.MONOSPACE);
        engineModalLogView.setPadding(dp(10), dp(8), dp(10), dp(8));
        engineModalLogView.setTextIsSelectable(true);
        String tail = readEngineLogTail(60);
        engineModalLogView.setText(tail.isEmpty() ? "(尚未启动引擎)" : tail);
        lSv.addView(engineModalLogView);
        sheet.addView(lSv, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(140)));

        sv.addView(sheet);
        openBottomSheet(sv, replaceInPlace);
    }

    // 3. 5-Level Thinking Budget Bottom Sheet
    private void openThinkingSheet() {
        LinearLayout sheet = new LinearLayout(this);
        sheet.setOrientation(LinearLayout.VERTICAL);
        sheet.setPadding(dp(18), dp(6), dp(18), dp(22));

        TextView ttl = new TextView(this);
        ttl.setText("思考强度");
        ttl.setTextColor(pal.textPrimary);
        ttl.setTextSize(16.5f);
        ttl.setTypeface(null, Typeface.BOLD);
        LinearLayout.LayoutParams tLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        tLp.bottomMargin = dp(12);
        sheet.addView(ttl, tLp);

        for (int i = 0; i < ChatStore.BUDGET_VALUES.length; i++) {
            final int bVal = ChatStore.BUDGET_VALUES[i];
            boolean sel = (store.settings.reasoningBudget == bVal);
            LinearLayout row = new LinearLayout(this);
            row.setOrientation(LinearLayout.HORIZONTAL);
            row.setGravity(Gravity.CENTER_VERTICAL);
            row.setPadding(dp(14), dp(11), dp(14), dp(11));
            row.setBackground(pill(sel ? pal.surfacePill : Color.TRANSPARENT,
                    sel ? pal.textPrimary : pal.divider, dp(1), 14));

            LinearLayout tx = new LinearLayout(this);
            tx.setOrientation(LinearLayout.VERTICAL);
            TextView n = new TextView(this);
            n.setText(ChatStore.BUDGET_NAMES[i]);
            n.setTextColor(pal.textPrimary);
            n.setTextSize(14.5f);
            n.setTypeface(null, Typeface.BOLD);
            TextView ds = new TextView(this);
            ds.setText(ChatStore.BUDGET_DESCS[i]);
            ds.setTextColor(pal.textSecondary);
            ds.setTextSize(12f);
            tx.addView(n);
            tx.addView(ds);
            row.addView(tx, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

            if (sel) {
                ImageView ck = new ImageView(this);
                ck.setImageDrawable(Icons.of(Icons.Kind.CHECK, pal.textPrimary, dp(18)));
                row.addView(ck, new LinearLayout.LayoutParams(dp(18), dp(18)));
            }
            row.setOnClickListener(v -> {
                store.settings.applyOfficialRecipe(bVal);
                store.save();
                syncComposerControls();
                Toast.makeText(this,
                        "已套用官方默认参数（" + store.settings.officialRecipeSummary() + "）",
                        Toast.LENGTH_SHORT).show();
                closeBottomSheet(null);
            });
            LinearLayout.LayoutParams rLp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            rLp.bottomMargin = dp(7);
            sheet.addView(row, rLp);
        }

        openBottomSheet(sheet, false);
    }

    // 4. System Prompt & Sampling Parameters Sheet
    private void openParamsSheet() {
        openParamsSheet(false);
    }

    private void openParamsSheet(boolean replaceInPlace) {
        ScrollView sv = new ScrollView(this);
        sv.setVerticalScrollBarEnabled(false);

        LinearLayout sheet = new LinearLayout(this);
        sheet.setOrientation(LinearLayout.VERTICAL);
        sheet.setPadding(dp(18), dp(6), dp(18), dp(22));

        LinearLayout hdr = new LinearLayout(this);
        hdr.setOrientation(LinearLayout.HORIZONTAL);
        hdr.setGravity(Gravity.CENTER_VERTICAL);
        TextView ttl = new TextView(this);
        ttl.setText("系统提示词与采样参数");
        ttl.setTextColor(pal.textPrimary);
        ttl.setTextSize(16.5f);
        ttl.setTypeface(null, Typeface.BOLD);
        hdr.addView(ttl, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView rstBtn = new TextView(this);
        rstBtn.setText("恢复官方默认");
        rstBtn.setTextColor(pal.textSecondary);
        rstBtn.setTextSize(12.5f);
        rstBtn.setPadding(dp(10), dp(5), dp(10), dp(5));
        rstBtn.setBackground(pill(pal.surfacePill, pal.divider, dp(1), 99));
        rstBtn.setOnClickListener(v -> {
            store.settings.resetDefaults();
            store.save();
            syncComposerControls();
            openParamsSheet(true);
        });
        hdr.addView(rstBtn);
        sheet.addView(hdr);

        // Live Official Qwen4 Recipe Card (shows auto-injected system directive + recipe status!)
        LinearLayout recCard = new LinearLayout(this);
        recCard.setOrientation(LinearLayout.VERTICAL);
        recCard.setPadding(dp(12), dp(9), dp(12), dp(9));
        recCard.setBackground(pill(pal.surfaceCode, pal.divider, dp(1), 12));
        LinearLayout recTop = new LinearLayout(this);
        recTop.setOrientation(LinearLayout.HORIZONTAL);
        recTop.setGravity(Gravity.CENTER_VERTICAL);
        TextView recLbl = new TextView(this);
        recLbl.setText("官方自动系统指令（随思考档位同步）");
        recLbl.setTextColor(pal.textMuted);
        recLbl.setTextSize(11.5f);
        recTop.addView(recLbl, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        TextView recBadge = new TextView(this);
        recBadge.setText(store.settings.customSampling ? "已手动微调" : "官方推荐默认");
        recBadge.setTextColor(store.settings.customSampling ? pal.statusLoading : pal.statusReady);
        recBadge.setTextSize(11f);
        recBadge.setTypeface(null, Typeface.BOLD);
        recTop.addView(recBadge);
        recCard.addView(recTop);

        TextView recSys = new TextView(this);
        recSys.setText(ChatStore.officialSystemHeader(store.settings.reasoningBudget));
        recSys.setTextColor(pal.textPrimary);
        recSys.setTextSize(12.5f);
        recSys.setTypeface(Typeface.MONOSPACE);
        LinearLayout.LayoutParams rsLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        rsLp.topMargin = dp(4);
        recCard.addView(recSys, rsLp);

        LinearLayout.LayoutParams rcLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        rcLp.topMargin = dp(10);
        sheet.addView(recCard, rcLp);

        // Optional User System Prompt Editor
        TextView spLbl = new TextView(this);
        spLbl.setText("补充 System Prompt（可选，官方默认留空）");
        spLbl.setTextColor(pal.textMuted);
        spLbl.setTextSize(12f);
        spLbl.setTypeface(null, Typeface.BOLD);
        LinearLayout.LayoutParams spLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        spLp.topMargin = dp(10);
        spLp.bottomMargin = dp(6);
        sheet.addView(spLbl, spLp);

        final EditText spEdit = new EditText(this);
        spEdit.setText(store.settings.systemPrompt);
        spEdit.setHint("留空仅使用上方 Qwen4 官方系统指令…");
        spEdit.setHintTextColor(pal.textMuted);
        spEdit.setTextColor(pal.textPrimary);
        spEdit.setTextSize(13.5f);
        spEdit.setMinLines(2);
        spEdit.setMaxLines(5);
        spEdit.setGravity(Gravity.TOP | Gravity.START);
        spEdit.setPadding(dp(12), dp(10), dp(12), dp(10));
        spEdit.setBackground(pill(pal.surfacePill, pal.divider, dp(1), 14));
        spEdit.addTextChangedListener(new TextWatcher() {
            @Override public void beforeTextChanged(CharSequence s, int a, int b, int c) {}
            @Override public void onTextChanged(CharSequence s, int a, int b, int c) {}
            @Override public void afterTextChanged(Editable s) {
                store.settings.systemPrompt = s.toString();
                store.save();
                syncComposerControls();
            }
        });
        sheet.addView(spEdit, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        // Quick System Prompt Presets
        LinearLayout pRow = new LinearLayout(this);
        pRow.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams prLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        prLp.topMargin = dp(8);
        prLp.bottomMargin = dp(14);
        String[][] presets = {
                {"清空", ""},
                {"代码专家", "你是一位资深系统与全栈工程师，给出准确、可直接运行的高质量代码与简洁解释。"},
                {"严谨推理", "请逐步严谨分析问题，核对关键步骤与边界条件，最后给出清晰准确的结论。"},
                {"简洁直答", "请用简洁、直接、结构化的方式回答问题，避免冗长铺垫。"}
        };
        for (final String[] pr : presets) {
            TextView ch = new TextView(this);
            ch.setText(pr[0]);
            ch.setTextColor(pal.textSecondary);
            ch.setTextSize(12f);
            ch.setPadding(dp(10), dp(5), dp(10), dp(5));
            ch.setBackground(pill(pal.surfacePill, pal.divider, dp(1), 99));
            ch.setOnClickListener(v -> spEdit.setText(pr[1]));
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            lp.rightMargin = dp(6);
            pRow.addView(ch, lp);
        }
        sheet.addView(pRow, prLp);

        // Sampling Sliders (official Qwen4 defaults auto-applied by thinking depth; user edits set customSampling)
        addSlider(sheet, "Temperature（思考 1.00 / 关闭 0.70）", 0, 30, Math.round(store.settings.temperature * 20f),
                p -> String.format(Locale.US, "%.2f", p / 20f),
                p -> { store.settings.temperature = p / 20f; store.settings.customSampling = true; store.save(); });

        addSlider(sheet, "Top-P（思考 0.95 / 关闭 0.80）", 2, 20, Math.round(store.settings.topP * 20f),
                p -> String.format(Locale.US, "%.2f", p / 20f),
                p -> { store.settings.topP = p / 20f; store.settings.customSampling = true; store.save(); });

        addSlider(sheet, "Min-P（默认 0.05 · 0.00 关闭）", 0, 50, Math.round(store.settings.minP * 100f),
                p -> String.format(Locale.US, "%.2f", p / 100f),
                p -> { store.settings.minP = p / 100f; store.settings.customSampling = true; store.save(); });

        addSlider(sheet, "Top-K（官方默认 20）", 1, 64, store.settings.topK,
                String::valueOf,
                p -> { store.settings.topK = p; store.settings.customSampling = true; store.save(); });

        addSlider(sheet, "Presence Penalty（思考 0.60 / 关闭 1.50）", 0, 25, Math.round(store.settings.presencePenalty * 10f),
                p -> String.format(Locale.US, "%.2f", p / 10f),
                p -> { store.settings.presencePenalty = p / 10f; store.settings.customSampling = true; store.save(); });

        addSlider(sheet, "Frequency Penalty（默认 0.00）", 0, 20, Math.round(store.settings.frequencyPenalty * 20f),
                p -> String.format(Locale.US, "%.2f", p / 20f),
                p -> { store.settings.frequencyPenalty = p / 20f; store.settings.customSampling = true; store.save(); });

        addSlider(sheet, "DRY 序列防复读（默认 0.80 · 0.00 关闭）", 0, 30, Math.round(store.settings.dryMultiplier * 10f),
                p -> String.format(Locale.US, "%.2f", p / 10f),
                p -> { store.settings.dryMultiplier = p / 10f; store.settings.customSampling = true; store.save(); });

        addSlider(sheet, "Repeat Penalty（官方默认 1.00）", 0, 25, Math.round((store.settings.repeatPenalty - 1.0f) * 50f),
                p -> String.format(Locale.US, "%.2f", 1.0f + p / 50f),
                p -> { store.settings.repeatPenalty = 1.0f + p / 50f; store.settings.customSampling = true; store.save(); });

        addSlider(sheet, "Max Tokens", 1, 28, Math.max(1, store.settings.maxTokens / 128),
                p -> String.valueOf(p * 128),
                p -> { store.settings.maxTokens = p * 128; store.settings.customSampling = true; store.save(); });

        // Done / Clear Chat row
        LinearLayout ftr = new LinearLayout(this);
        ftr.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams fLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        fLp.topMargin = dp(8);

        TextView clrBtn = makeOutlinePillBtn("清空当前对话");
        clrBtn.setTextColor(pal.danger);
        clrBtn.setOnClickListener(v -> {
            abortGeneration();
            ChatStore.Conversation c = store.active();
            c.messages.clear();
            c.title = "新对话";
            c.updatedAt = System.currentTimeMillis();
            store.save();
            renderFeed();
            closeBottomSheet(null);
        });
        LinearLayout.LayoutParams b1 = new LinearLayout.LayoutParams(0, dp(42), 1f);
        b1.rightMargin = dp(8);
        ftr.addView(clrBtn, b1);

        TextView okBtn = new TextView(this);
        okBtn.setText("完成");
        okBtn.setTextColor(pal.accentFg);
        okBtn.setTextSize(14f);
        okBtn.setTypeface(null, Typeface.BOLD);
        okBtn.setGravity(Gravity.CENTER);
        okBtn.setBackground(pill(pal.accentBg, 0, 0, 99));
        okBtn.setOnClickListener(v -> closeBottomSheet(null));
        ftr.addView(okBtn, new LinearLayout.LayoutParams(0, dp(42), 1f));
        sheet.addView(ftr, fLp);

        sv.addView(sheet);
        openBottomSheet(sv, replaceInPlace);
    }

    private interface IntFmt { String format(int val); }
    private interface IntCb  { void onChange(int val); }

    private void addSlider(LinearLayout parent, String title, final int min, int max, int current,
                           final IntFmt fmt, final IntCb cb) {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(12), dp(9), dp(12), dp(8));
        box.setBackground(pill(pal.surfacePill, pal.divider, dp(1), 12));

        LinearLayout top = new LinearLayout(this);
        top.setOrientation(LinearLayout.HORIZONTAL);
        TextView lbl = new TextView(this);
        lbl.setText(title);
        lbl.setTextColor(pal.textPrimary);
        lbl.setTextSize(13f);
        top.addView(lbl, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        final int clamped = Math.max(min, Math.min(max, current));
        final TextView valTv = new TextView(this);
        valTv.setText(fmt.format(clamped));
        valTv.setTextColor(pal.textSecondary);
        valTv.setTextSize(13f);
        valTv.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        top.addView(valTv);
        box.addView(top);

        SeekBar sb = new SeekBar(this);
        sb.setMax(max - min);
        sb.setProgress(clamped - min);
        sb.setThumbTintList(ColorStateList.valueOf(pal.accentBg));
        sb.setProgressTintList(ColorStateList.valueOf(pal.accentBg));
        sb.setProgressBackgroundTintList(ColorStateList.valueOf(pal.divider));
        sb.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override public void onProgressChanged(SeekBar seekBar, int p, boolean fromUser) {
                int v = min + p;
                valTv.setText(fmt.format(v));
                if (fromUser) cb.onChange(v);
            }
            @Override public void onStartTrackingTouch(SeekBar s) {}
            @Override public void onStopTrackingTouch(SeekBar s) {}
        });
        box.addView(sb);

        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.bottomMargin = dp(8);
        parent.addView(box, lp);
    }

    private TextView makeOutlinePillBtn(String label) {
        TextView tv = new TextView(this);
        tv.setText(label);
        tv.setTextColor(pal.textPrimary);
        tv.setTextSize(13.5f);
        tv.setTypeface(null, Typeface.BOLD);
        tv.setGravity(Gravity.CENTER);
        tv.setBackground(pill(pal.surfacePill, pal.divider, dp(1), 99));
        return tv;
    }

    private interface TextCb { void onOk(String value); }

    private void showTextInputDialog(String title, String initial, boolean multiLine, final TextCb onOk) {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setBackground(pill(pal.bgElevated, pal.divider, dp(1), 18));
        box.setPadding(dp(18), dp(16), dp(18), dp(16));

        TextView tv = new TextView(this);
        tv.setText(title);
        tv.setTextColor(pal.textPrimary);
        tv.setTextSize(16f);
        tv.setTypeface(null, Typeface.BOLD);
        box.addView(tv);

        final EditText et = new EditText(this);
        et.setText(initial);
        et.setTextColor(pal.textPrimary);
        et.setTextSize(14.5f);
        et.setPadding(dp(12), dp(10), dp(12), dp(10));
        et.setBackground(pill(pal.surfacePill, pal.divider, dp(1), 12));
        if (multiLine) {
            et.setMinLines(3);
            et.setMaxLines(6);
            et.setGravity(Gravity.TOP | Gravity.START);
        } else {
            et.setSingleLine(true);
        }
        et.setSelection(et.getText().length());
        LinearLayout.LayoutParams eLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        eLp.topMargin = dp(12);
        eLp.bottomMargin = dp(14);
        box.addView(et, eLp);

        LinearLayout btns = new LinearLayout(this);
        btns.setOrientation(LinearLayout.HORIZONTAL);
        btns.setGravity(Gravity.END);

        TextView cancel = makeOutlinePillBtn("取消");
        cancel.setPadding(dp(18), dp(9), dp(18), dp(9));
        cancel.setOnClickListener(v -> closeCenterModal(null));
        LinearLayout.LayoutParams cLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        cLp.rightMargin = dp(8);
        btns.addView(cancel, cLp);

        TextView ok = new TextView(this);
        ok.setText("确定");
        ok.setTextColor(pal.accentFg);
        ok.setTextSize(13.5f);
        ok.setTypeface(null, Typeface.BOLD);
        ok.setPadding(dp(20), dp(9), dp(20), dp(9));
        ok.setBackground(pill(pal.accentBg, 0, 0, 99));
        ok.setOnClickListener(v -> {
            final String val = et.getText().toString();
            closeCenterModal(() -> onOk.onOk(val));
        });
        btns.addView(ok);
        box.addView(btns);

        openCenterModal(box);
        et.requestFocus();
        et.postDelayed(() -> {
            try {
                InputMethodManager imm = (InputMethodManager) getSystemService(INPUT_METHOD_SERVICE);
                if (imm != null) imm.showSoftInput(et, InputMethodManager.SHOW_IMPLICIT);
            } catch (Throwable ignored) {}
        }, 80);
    }

    // =========================================================================
    // OFFLINE HTML / SVG ARTIFACT SANDBOX PREVIEW
    // =========================================================================
    private static String extractHtmlTitle(String lang, String code) {
        if (code != null) {
            Matcher m = Pattern.compile("<title[^>]*>(.*?)</title>", Pattern.CASE_INSENSITIVE | Pattern.DOTALL).matcher(code);
            if (m.find()) {
                String t = m.group(1).replaceAll("\\s+", " ").trim();
                if (!t.isEmpty()) {
                    return t.length() > 28 ? t.substring(0, 27) + "…" : t;
                }
            }
        }
        String l = (lang != null) ? lang.trim().toLowerCase(Locale.US) : "";
        String c = (code != null) ? code.trim().toLowerCase(Locale.US) : "";
        if (l.contains("svg") || c.startsWith("<svg")) return "SVG 预览";
        return "HTML 预览";
    }

    private String prepareArtifactHtml(String lang, String code) {
        String raw = (code != null) ? code.trim() : "";
        String low = raw.toLowerCase(Locale.US);
        String l = (lang != null) ? lang.trim().toLowerCase(Locale.US) : "";
        String bgHex = pal.dark ? "#111214" : "#FFFFFF";
        String fgHex = pal.dark ? "#F4F4F5" : "#111214";

        if ((l.contains("svg") || low.startsWith("<svg")) && !low.contains("<html") && !low.contains("<body")) {
            return "<!DOCTYPE html><html><head><meta charset=\"utf-8\">"
                    + "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
                    + "<style>html,body{margin:0;padding:16px;min-height:100vh;box-sizing:border-box;"
                    + "background:" + bgHex + ";color:" + fgHex + ";display:flex;align-items:center;"
                    + "justify-content:center;font-family:system-ui,-apple-system,sans-serif;}"
                    + "svg{max-width:100%;height:auto;}</style></head><body>" + raw + "</body></html>";
        }
        if (low.contains("<!doctype") || low.contains("<html")) {
            if (!low.contains("name=\"viewport\"") && !low.contains("name='viewport'")) {
                Matcher hm = Pattern.compile("(<head\\b[^>]*>)", Pattern.CASE_INSENSITIVE).matcher(raw);
                if (hm.find()) {
                    return raw.substring(0, hm.end())
                            + "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
                            + raw.substring(hm.end());
                }
            }
            return raw;
        }
        return "<!DOCTYPE html><html><head><meta charset=\"utf-8\">"
                + "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
                + "<style>*{box-sizing:border-box;}html,body{margin:0;padding:16px;"
                + "background:" + bgHex + ";color:" + fgHex
                + ";font-family:system-ui,-apple-system,sans-serif;line-height:1.5;}</style></head><body>"
                + raw + "</body></html>";
    }

    private void destroyArtifactWebView() {
        if (artifactWebView != null) {
            try {
                artifactWebView.stopLoading();
                artifactWebView.loadUrl("about:blank");
                artifactWebView.clearHistory();
                artifactWebView.removeAllViews();
                artifactWebView.destroy();
            } catch (Throwable ignored) {}
            artifactWebView = null;
        }
    }

    private void openArtifactPreview(String lang, String code) {
        if (artifactOverlay == null) return;
        destroyArtifactWebView();
        artifactOverlay.removeAllViews();

        final String rawCode = (code != null) ? code : "";
        final String preparedHtml = prepareArtifactHtml(lang, rawCode);

        LinearLayout container = new LinearLayout(this);
        container.setOrientation(LinearLayout.VERTICAL);
        container.setBackgroundColor(pal.bg);

        // Top toolbar (52dp)
        LinearLayout toolbar = new LinearLayout(this);
        toolbar.setOrientation(LinearLayout.HORIZONTAL);
        toolbar.setGravity(Gravity.CENTER_VERTICAL);
        toolbar.setPadding(dp(12), dp(6), dp(12), dp(6));

        FrameLayout closeBtn = makeCircleIconBtn(Icons.Kind.CLOSE, 36, 17);
        closeBtn.setOnClickListener(v -> closeArtifactPreview());
        toolbar.addView(closeBtn, new LinearLayout.LayoutParams(dp(36), dp(36)));

        LinearLayout titleCol = new LinearLayout(this);
        titleCol.setOrientation(LinearLayout.VERTICAL);
        TextView titleTv = new TextView(this);
        titleTv.setText(extractHtmlTitle(lang, rawCode));
        titleTv.setTextColor(pal.textPrimary);
        titleTv.setTextSize(15f);
        titleTv.setTypeface(null, Typeface.BOLD);
        titleTv.setSingleLine(true);
        titleTv.setEllipsize(TextUtils.TruncateAt.END);
        titleCol.addView(titleTv);

        TextView subTv = new TextView(this);
        subTv.setText("离线沙箱 · 无网络访问");
        subTv.setTextColor(pal.textMuted);
        subTv.setTextSize(11f);
        subTv.setSingleLine(true);
        titleCol.addView(subTv);

        LinearLayout.LayoutParams tLp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        tLp.leftMargin = dp(8);
        tLp.rightMargin = dp(6);
        toolbar.addView(titleCol, tLp);

        final TextView modeBtn = makeOutlinePillBtn("源码");
        modeBtn.setTextSize(12.5f);
        modeBtn.setPadding(dp(12), dp(6), dp(12), dp(6));
        LinearLayout.LayoutParams mLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        mLp.rightMargin = dp(6);
        toolbar.addView(modeBtn, mLp);

        FrameLayout reloadBtn = makeCircleIconBtn(Icons.Kind.REFRESH, 34, 16);
        LinearLayout.LayoutParams rLp = new LinearLayout.LayoutParams(dp(34), dp(34));
        rLp.rightMargin = dp(6);
        toolbar.addView(reloadBtn, rLp);

        FrameLayout copyBtn = makeCircleIconBtn(Icons.Kind.COPY, 34, 16);
        copyBtn.setOnClickListener(v -> copyText(rawCode));
        toolbar.addView(copyBtn, new LinearLayout.LayoutParams(dp(34), dp(34)));

        container.addView(toolbar, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(52)));

        View div = new View(this);
        div.setBackgroundColor(pal.divider);
        container.addView(div, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1)));

        // Content stack: strict offline WebView <-> selectable source code viewer
        FrameLayout content = new FrameLayout(this);

        final ScrollView sourceScroll = new ScrollView(this);
        sourceScroll.setBackgroundColor(pal.surfaceCode);
        sourceScroll.setVisibility(View.GONE);
        HorizontalScrollView srcHsv = new HorizontalScrollView(this);
        TextView srcTv = new TextView(this);
        srcTv.setText(rawCode);
        srcTv.setTextColor(pal.textPrimary);
        srcTv.setTextSize(12.5f);
        srcTv.setTypeface(Typeface.MONOSPACE);
        srcTv.setLineSpacing(dp(3), 1f);
        srcTv.setPadding(dp(14), dp(12), dp(14), dp(18));
        srcTv.setTextIsSelectable(true);
        srcHsv.addView(srcTv);
        sourceScroll.addView(srcHsv, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        boolean webReady = false;
        try {
            final WebView wv = new WebView(this);
            wv.setBackgroundColor(pal.dark ? 0xFF111214 : Color.WHITE);
            WebSettings s = wv.getSettings();
            s.setJavaScriptEnabled(true);
            s.setDomStorageEnabled(true);
            s.setUseWideViewPort(true);
            s.setLoadWithOverviewMode(true);
            s.setBuiltInZoomControls(true);
            s.setDisplayZoomControls(false);
            s.setAllowFileAccess(false);
            s.setAllowContentAccess(false);
            s.setBlockNetworkLoads(true);
            s.setBlockNetworkImage(true);
            s.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);

            wv.setWebViewClient(new WebViewClient() {
                @Override
                public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest req) {
                    Uri u = (req != null) ? req.getUrl() : null;
                    String scheme = (u != null) ? u.getScheme() : null;
                    if (scheme != null && !scheme.equalsIgnoreCase("about") && !scheme.equalsIgnoreCase("data")) {
                        return new WebResourceResponse("text/plain", "utf-8", 403, "Offline Sandbox",
                                null, new ByteArrayInputStream(new byte[0]));
                    }
                    return null;
                }

                @Override
                public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest req) {
                    Uri u = (req != null) ? req.getUrl() : null;
                    String sUrl = (u != null) ? u.toString().toLowerCase(Locale.US) : "";
                    if (!sUrl.startsWith("about:blank") && !sUrl.startsWith("data:")) {
                        Toast.makeText(MainActivity.this, "离线沙箱已拦截外部跳转", Toast.LENGTH_SHORT).show();
                        return true;
                    }
                    return false;
                }
            });
            wv.setWebChromeClient(new WebChromeClient() {
                @Override
                public boolean onJsAlert(WebView view, String url, String message, JsResult result) {
                    Toast.makeText(MainActivity.this, message != null ? message : "", Toast.LENGTH_SHORT).show();
                    if (result != null) result.confirm();
                    return true;
                }
            });

            wv.loadDataWithBaseURL("about:blank", preparedHtml, "text/html", "UTF-8", null);
            artifactWebView = wv;
            webReady = true;

            content.addView(wv, new FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

            reloadBtn.setOnClickListener(v -> {
                if (artifactWebView != null) {
                    artifactWebView.loadDataWithBaseURL("about:blank", preparedHtml, "text/html", "UTF-8", null);
                }
            });
        } catch (Throwable t) {
            Toast.makeText(this, "系统 WebView 不可用，已切换源码视图", Toast.LENGTH_SHORT).show();
        }

        content.addView(sourceScroll, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        if (!webReady) {
            sourceScroll.setVisibility(View.VISIBLE);
            modeBtn.setVisibility(View.GONE);
            reloadBtn.setVisibility(View.GONE);
        } else {
            final boolean[] showSrc = new boolean[]{false};
            modeBtn.setOnClickListener(v -> {
                showSrc[0] = !showSrc[0];
                if (showSrc[0]) {
                    if (artifactWebView != null) artifactWebView.setVisibility(View.GONE);
                    sourceScroll.setVisibility(View.VISIBLE);
                    modeBtn.setText("预览");
                } else {
                    sourceScroll.setVisibility(View.GONE);
                    if (artifactWebView != null) artifactWebView.setVisibility(View.VISIBLE);
                    modeBtn.setText("源码");
                }
            });
        }

        container.addView(content, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));
        artifactOverlay.addView(container, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        artifactOverlay.animate().cancel();
        artifactOverlay.setAlpha(0f);
        artifactOverlay.setVisibility(View.VISIBLE);
        artifactOverlay.animate().alpha(1f).setDuration(160L).start();
        artifactOpen = true;
    }

    private void closeArtifactPreview() {
        if (artifactOverlay == null) return;
        artifactOpen = false;
        artifactOverlay.animate().cancel();
        artifactOverlay.setVisibility(View.GONE);
        artifactOverlay.removeAllViews();
        destroyArtifactWebView();
    }

    // =========================================================================
    // ENGINE LIFECYCLE, HEALTH POLLING & SYSTEM UTILS
    // =========================================================================
    private void startEngineFromUi() {
        if (!hasStoragePerm()) {
            requestStoragePerm();
            return;
        }
        String path = selectedModelPath;
        if (path == null || !new File(path).exists()) {
            List<ModelEntry> avail = scanLocalModels();
            if (!avail.isEmpty()) {
                path = avail.get(0).path;
                saveSelectedModel(path);
            }
        }
        if (path == null || !new File(path).exists()) {
            Toast.makeText(this, "未找到模型文件: " + (path != null ? path : EngineService.MODEL_HEX), Toast.LENGTH_LONG).show();
            return;
        }
        if (!new File(EngineService.MODEL_PLE).exists()) {
            Toast.makeText(this, "未找到 Engram 分片: " + EngineService.MODEL_PLE, Toast.LENGTH_LONG).show();
            return;
        }
        pendingSwitchModelPath = null;
        startEngineWith(PRESET_KEYS[selectedPresetIdx], Integer.MIN_VALUE, path);
    }

    private void tryBindRunningEngine() {
        if (serviceBound) return;
        try {
            serviceBound = bindService(new Intent(this, EngineService.class), engineConn, 0);
        } catch (Throwable ignored) {}
    }

    private void unbindEngineService() {
        if (serviceBound) {
            try { unbindService(engineConn); } catch (Throwable ignored) {}
            serviceBound = false;
        }
        engineBinder = null;
    }

    private void startEngineWith(String preset, int nDraftOverride, String modelPath) {
        dispatchEngineStartOrSwitch(EngineService.ACTION_START, preset, nDraftOverride, modelPath);
    }

    private void dispatchEngineStartOrSwitch(String action, String preset, int nDraftOverride, String modelPath) {
        String mp = (modelPath != null && !modelPath.trim().isEmpty()) ? modelPath.trim() : selectedModelPath;
        runningPresetKey = preset;
        runningModelPath = mp;
        engineStarting = true;
        engineHealthy = false;
        refreshUiState();

        Intent i = new Intent(this, EngineService.class);
        i.setAction(action);
        i.putExtra(EngineService.EXTRA_PRESET, preset);
        i.putExtra(EngineService.EXTRA_MODEL_PATH, mp);
        if (nDraftOverride != Integer.MIN_VALUE) {
            i.putExtra(EngineService.EXTRA_NDRAFT, nDraftOverride);
        }
        try {
            startForegroundService(i);
            tryBindRunningEngine();
        } catch (Throwable t) {
            engineStarting = false;
            engineHealthy = false;
            refreshUiState();
            Toast.makeText(this, "后台受限，请回到前台再切换引擎", Toast.LENGTH_SHORT).show();
        }
    }

    private void stopEngine() {
        stopEngineInternal(true);
    }

    private void stopEngineInternal(boolean clearPendingSwitch) {
        if (clearPendingSwitch) pendingSwitchModelPath = null;
        abortGeneration();
        unbindEngineService();
        runningPresetKey = null;
        runningModelPath = null;
        engineStarting = false;
        engineHealthy = false;
        refreshUiState();

        Intent i = new Intent(this, EngineService.class);
        i.setAction(EngineService.ACTION_STOP);
        startService(i);
    }

    private void pollEngineStatus() {
        if (permBanner != null) permBanner.setVisibility(hasStoragePerm() ? View.GONE : View.VISIBLE);
        if (engineBinder == null && engineStarting) {
            tryBindRunningEngine();
        }
        final IBinder svc = engineBinder;
        new Thread(() -> {
            int st = EngineService.STATE_IDLE;
            if (svc != null && svc.isBinderAlive()) {
                Parcel d = Parcel.obtain();
                Parcel r = Parcel.obtain();
                try {
                    d.writeInterfaceToken(EngineService.IPC_DESC);
                    if (svc.transact(EngineService.TX_GET_STATUS, d, r, 0)) {
                        r.readException();
                        st = r.readInt();
                        String p = r.readString();
                        if (p != null) runningPresetKey = p;
                        try {
                            String mp = r.readString();
                            if (mp != null && !mp.isEmpty()) runningModelPath = mp;
                        } catch (Throwable ignored) {}
                    }
                } catch (Throwable ignored) {
                } finally {
                    d.recycle();
                    r.recycle();
                }
            }
            final int finalState = st;
            final String tail = readEngineLogTail(40);
            handler.post(() -> {
                if (finalState == EngineService.STATE_READY) {
                    boolean changed = !engineHealthy || engineStarting;
                    engineHealthy = true;
                    engineStarting = false;
                    if (changed) refreshUiState();
                } else if (finalState == EngineService.STATE_LOADING) {
                    boolean changed = !engineStarting || engineHealthy;
                    engineHealthy = false;
                    engineStarting = true;
                    if (changed) refreshUiState();
                    if (welcomeSubHint != null && !tail.isEmpty()) {
                        String[] lines = tail.trim().split("\n");
                        welcomeSubHint.setText(lines[lines.length - 1]);
                    }
                } else if (finalState == EngineService.STATE_ERROR) {
                    engineHealthy = false;
                    engineStarting = false;
                    refreshUiState();
                } else if (svc == null && !engineStarting) {
                    if (engineHealthy) {
                        engineHealthy = false;
                        refreshUiState();
                    }
                }
                if (engineModalLogView != null && bottomSheetOpen && !tail.isEmpty()) {
                    engineModalLogView.setText(tail);
                }
            });
        }).start();
    }

    private void updateMemInfo() {
        ActivityManager am = (ActivityManager) getSystemService(ACTIVITY_SERVICE);
        if (am != null) {
            ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
            am.getMemoryInfo(mi);
            lastAvailGb = mi.availMem / (1024.0 * 1024.0 * 1024.0);
            if (engineModalRamText != null) {
                engineModalRamText.setText(String.format(Locale.US, "可用内存 %.1f GB", lastAvailGb));
            }
        }
    }

    private String readEngineLogTail(int lines) {
        File logDir = getExternalFilesDir(null);
        File f = new File(logDir != null ? logDir : getFilesDir(), "engine.log");
        if (!f.exists()) return "";
        try (BufferedReader br = new BufferedReader(new FileReader(f))) {
            String[] ring = new String[lines];
            int idx = 0, count = 0;
            String line;
            while ((line = br.readLine()) != null) {
                ring[idx % lines] = line;
                idx++;
                count++;
            }
            int n = Math.min(count, lines);
            StringBuilder sb = new StringBuilder();
            for (int i = count - n; i < count; i++) sb.append(ring[i % lines]).append('\n');
            return sb.toString();
        } catch (Throwable t) {
            return "";
        }
    }

    private void copyText(String text) {
        try {
            ClipboardManager cm = (ClipboardManager) getSystemService(CLIPBOARD_SERVICE);
            if (cm != null) {
                cm.setPrimaryClip(ClipData.newPlainText("Qwen4", text != null ? text : ""));
                Toast.makeText(this, "已复制", Toast.LENGTH_SHORT).show();
            }
        } catch (Throwable ignored) {}
    }

    private boolean hasStoragePerm() {
        return Build.VERSION.SDK_INT < 30 || Environment.isExternalStorageManager();
    }

    private void requestStoragePerm() {
        if (Build.VERSION.SDK_INT >= 30) {
            try {
                Intent i = new Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION);
                i.setData(Uri.parse("package:" + getPackageName()));
                startActivity(i);
            } catch (Throwable t) {
                startActivity(new Intent(Settings.ACTION_MANAGE_ALL_FILES_ACCESS_PERMISSION));
            }
        }
    }

    private void requestNotifIfNeeded() {
        if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission("android.permission.POST_NOTIFICATIONS") != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{"android.permission.POST_NOTIFICATIONS"}, 10);
        }
    }

    @Override
    public void onBackPressed() {
        if (artifactOpen) {
            closeArtifactPreview();
            return;
        }
        if (modalOpen) {
            closeCenterModal(null);
            return;
        }
        if (bottomSheetOpen) {
            closeBottomSheet(null);
            return;
        }
        if (drawerOpen) {
            closeHistoryDrawer(null);
            return;
        }
        super.onBackPressed();
    }

    @Override
    protected void onDestroy() {
        destroyArtifactWebView();
        abortGeneration();
        unbindEngineService();
        drawerPhysics.cancel();
        sheetPhysics.cancel();
        if (streamFrameScheduled) {
            Choreographer.getInstance().removeFrameCallback(streamFrameCb);
            streamFrameScheduled = false;
        }
        if (modalHost != null) modalHost.animate().cancel();
        handler.removeCallbacks(pollTask);
        handler.removeCallbacks(prefillTickTask);
        super.onDestroy();
    }
}
