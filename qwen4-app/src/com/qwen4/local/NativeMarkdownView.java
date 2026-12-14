package com.qwen4.local;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.ColorFilter;
import android.graphics.Paint;
import android.graphics.PixelFormat;
import android.graphics.Rect;
import android.graphics.Typeface;
import android.graphics.drawable.Drawable;
import android.graphics.drawable.GradientDrawable;
import android.text.SpannableStringBuilder;
import android.text.Spanned;
import android.text.style.BackgroundColorSpan;
import android.text.style.ForegroundColorSpan;
import android.text.style.RelativeSizeSpan;
import android.text.style.StrikethroughSpan;
import android.text.style.StyleSpan;
import android.text.style.TypefaceSpan;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewConfiguration;
import android.view.ViewGroup;
import android.view.ViewParent;
import android.widget.HorizontalScrollView;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TableLayout;
import android.widget.TableRow;
import android.widget.TextView;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/**
 * Pure native Android Markdown + collapsible <think> block view.
 * Zero WebView overhead; ultra-fast incremental updates during 30+ tok/s streaming.
 */
public final class NativeMarkdownView extends LinearLayout {
    public interface CopyHandler {
        void onCopy(String text);
    }

    public interface AlertActions {
        void onRetryLowerBudget();
        void onRetrySame();
        void onOpenParams();
        void onNewChat();
    }

    public interface ArtifactHandler {
        void onPreviewArtifact(String lang, String code);
    }

    private final ThemePalette pal;
    private final CopyHandler copyHandler;
    private final AlertActions alertActions;
    private final ArtifactHandler artifactHandler;

    // Live prefill progress section (shown during long prefill so UI never feels frozen!)
    private LinearLayout prefillWrap;
    private TextView prefillStatusText;
    private View prefillBarFill;
    private String lastPrefillText = "";
    private float lastPrefillFrac = -1f;

    // Collapsible think section (reused across live streaming frames with zero layout churn!)
    private LinearLayout thinkContainer;
    private TextView thinkHeaderText;
    private ImageView thinkChevron;
    private TextView thinkBodyText;
    private TextView thinkWarnText;
    private boolean thinkExpanded = false;
    private boolean thinkChevronInit = false;
    private boolean userToggledThink = false;
    private String lastHeaderText = "";
    private String lastThinkText = "";
    private String lastThinkWarn = "";
    private String lastAnswerText = "";
    private int lastHeaderColor = 0;

    // Answer section + live incremental Markdown block slots + non-blocking loop warning + alert card
    private LinearLayout answerContainer;
    private TextView placeholderText;
    private TextView answerWarnText;
    private String lastAnswerWarn = "";
    private String boundMsgId = null;
    private boolean liveThinkLoopSeen = false;
    private boolean liveAnswerLoopSeen = false;
    private final List<BlockSlot> blockSlots = new ArrayList<>();
    private boolean blocksFinalizedSelectable = false;
    private LinearLayout alertBox;

    private static final int BLK_HEADING = 1;
    private static final int BLK_CODE    = 2;
    private static final int BLK_HR      = 3;
    private static final int BLK_TABLE   = 4;
    private static final int BLK_QUOTE   = 5;
    private static final int BLK_LIST    = 6;
    private static final int BLK_PARA    = 7;

    private static final class MdBlock {
        int type;
        int level;            // heading 1..6
        String lang = "";     // code fence language
        String text = "";     // heading / code / quote / para text
        String raw = "";      // full raw key for fast O(1) diff skip
        List<String[]> rows;  // table rows or list [marker, text] items
    }

    private static final class BlockSlot {
        int type;
        int level;
        String raw = "";
        View root;
        TextView bodyTv;
        TextView langTv;
        View previewBtn;
        View bottomPreviewBar;
        final String[] codeHolder = new String[]{""};
        final String[] langHolder = new String[]{""};
        TableLayout tableLayout;
        int tableCols;
        final List<TableRow> tableRows = new ArrayList<>();
        final List<View> tableDividers = new ArrayList<>();
        final List<String[]> tableCellRaw = new ArrayList<>();
        final List<TextView[]> tableCellViews = new ArrayList<>();
    }

    /** HorizontalScrollView that cooperates cleanly with outer vertical ChatScrollView during 120Hz live streaming. */
    private static final class NestedHorizontalScrollView extends HorizontalScrollView {
        private final int touchSlop;
        private final boolean liveMode;
        private float downRawX, downRawY;
        private boolean decided = false;

        NestedHorizontalScrollView(Context ctx, boolean liveMode) {
            super(ctx);
            this.liveMode = liveMode;
            this.touchSlop = ViewConfiguration.get(ctx).getScaledTouchSlop();
        }

        @Override
        public boolean requestChildRectangleOnScreen(View child, Rect rectangle, boolean immediate) {
            if (liveMode) return false;
            return super.requestChildRectangleOnScreen(child, rectangle, immediate);
        }

        @Override
        public boolean dispatchTouchEvent(MotionEvent ev) {
            int act = ev.getActionMasked();
            ViewParent parent = getParent();
            if (act == MotionEvent.ACTION_DOWN) {
                downRawX = ev.getRawX();
                downRawY = ev.getRawY();
                decided = false;
                if (parent != null && (canScrollHorizontally(-1) || canScrollHorizontally(1))) {
                    parent.requestDisallowInterceptTouchEvent(true);
                }
            } else if (act == MotionEvent.ACTION_MOVE && !decided) {
                float dx = Math.abs(ev.getRawX() - downRawX);
                float dy = Math.abs(ev.getRawY() - downRawY);
                if (dx > touchSlop || dy > touchSlop) {
                    decided = true;
                    if (parent != null) {
                        parent.requestDisallowInterceptTouchEvent(!(dy > dx * 1.25f));
                    }
                }
            } else if (act == MotionEvent.ACTION_UP || act == MotionEvent.ACTION_CANCEL) {
                decided = false;
                if (parent != null) {
                    parent.requestDisallowInterceptTouchEvent(false);
                }
            }
            return super.dispatchTouchEvent(ev);
        }
    }

    private static final Set<String> CODE_KEYWORDS = new HashSet<>(Arrays.asList(
            "def", "class", "return", "import", "from", "as", "if", "else", "elif", "for", "while",
            "with", "try", "except", "finally", "raise", "pass", "break", "continue", "yield",
            "async", "await", "lambda", "in", "not", "and", "or", "is", "None", "True", "False",
            "self", "public", "private", "protected", "static", "final", "void", "int", "long",
            "float", "double", "boolean", "char", "byte", "short", "const", "let", "var", "function",
            "struct", "typedef", "enum", "switch", "case", "default", "new", "this", "super",
            "null", "true", "false", "fn", "mut", "pub", "impl", "match", "use", "auto", "typename",
            "template", "namespace", "sizeof", "inline", "extern", "volatile", "unsigned", "signed",
            "SELECT", "FROM", "WHERE", "JOIN", "GROUP", "ORDER", "INSERT", "UPDATE", "DELETE", "CREATE"
    ));

    public NativeMarkdownView(Context ctx, ThemePalette pal, CopyHandler copyHandler,
                              AlertActions alertActions, ArtifactHandler artifactHandler) {
        super(ctx);
        this.pal = pal;
        this.copyHandler = copyHandler;
        this.alertActions = alertActions;
        this.artifactHandler = artifactHandler;
        setOrientation(VERTICAL);
        setLayoutParams(new LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
    }

    public static boolean isPreviewableArtifact(String lang, String code) {
        if (code == null) return false;
        String c = code.trim().toLowerCase(Locale.US);
        if (c.isEmpty()) return false;
        String l = (lang != null) ? lang.trim().toLowerCase(Locale.US) : "";
        if (l.equals("html") || l.equals("htm") || l.equals("xhtml")
                || l.equals("svg") || l.equals("image/svg+xml")) {
            return c.contains("<");
        }
        if (l.isEmpty() || l.equals("code") || l.equals("xml") || l.equals("txt")) {
            return c.startsWith("<!doctype html")
                    || c.startsWith("<html")
                    || c.startsWith("<svg")
                    || (c.contains("<html") && c.contains("</html>"))
                    || (c.contains("<svg") && c.contains("</svg>"));
        }
        return false;
    }

    private static int countLines(String s) {
        if (s == null || s.isEmpty()) return 0;
        int lines = 1;
        for (int i = 0; i < s.length(); i++) {
            if (s.charAt(i) == '\n') lines++;
        }
        return lines;
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    private GradientDrawable rounded(int fill, int stroke, int strokePx, int radDp) {
        GradientDrawable d = new GradientDrawable();
        d.setShape(GradientDrawable.RECTANGLE);
        d.setColor(fill);
        d.setCornerRadius(dp(radDp));
        if (strokePx > 0) d.setStroke(strokePx, stroke);
        return d;
    }

    private Drawable leftRailDrawable(final int color, final int widthPx, final int leftInsetPx) {
        return new Drawable() {
            private final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);
            {
                p.setColor(color);
                p.setStyle(Paint.Style.FILL);
            }
            @Override
            public void draw(Canvas canvas) {
                android.graphics.Rect b = getBounds();
                float l = b.left + leftInsetPx;
                float r = l + widthPx;
                float rad = widthPx * 0.5f;
                canvas.drawRoundRect(l, b.top + dp(2), r, b.bottom - dp(2), rad, rad, p);
            }
            @Override public void setAlpha(int alpha) { p.setAlpha(alpha); }
            @Override public void setColorFilter(ColorFilter cf) { p.setColorFilter(cf); }
            @Override public int getOpacity() { return PixelFormat.TRANSLUCENT; }
        };
    }

    private void ensurePrefillSection() {
        if (prefillWrap != null) return;
        Context ctx = getContext();
        prefillWrap = new LinearLayout(ctx);
        prefillWrap.setOrientation(VERTICAL);
        LayoutParams pwLp = new LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        pwLp.bottomMargin = dp(10);

        prefillStatusText = new TextView(ctx);
        prefillStatusText.setTextColor(pal.textSecondary);
        prefillStatusText.setTextSize(13f);
        prefillStatusText.setTypeface(null, Typeface.BOLD);
        prefillStatusText.setSingleLine(true);
        prefillStatusText.setFontFeatureSettings("tnum");
        prefillWrap.addView(prefillStatusText, new LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        // Subtle 2dp monochrome progress rail
        LinearLayout track = new LinearLayout(ctx);
        track.setOrientation(HORIZONTAL);
        track.setBackground(rounded(pal.divider, 0, 0, 99));
        LayoutParams trLp = new LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(2));
        trLp.topMargin = dp(7);
        prefillBarFill = new View(ctx);
        prefillBarFill.setBackground(rounded(pal.textPrimary, 0, 0, 99));
        track.addView(prefillBarFill, new LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 0.02f));
        View trackRem = new View(ctx);
        track.addView(trackRem, new LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 0.98f));
        prefillWrap.addView(track, trLp);

        addView(prefillWrap, 0, pwLp);
    }

    private void ensureThinkSection(boolean isLive) {
        if (thinkContainer != null) return;
        Context ctx = getContext();
        thinkContainer = new LinearLayout(ctx);
        thinkContainer.setOrientation(VERTICAL);
        LayoutParams tcLp = new LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        tcLp.bottomMargin = dp(10);

        LinearLayout hdr = new LinearLayout(ctx);
        hdr.setOrientation(HORIZONTAL);
        hdr.setGravity(Gravity.CENTER_VERTICAL);
        hdr.setPadding(0, dp(4), 0, dp(4));

        thinkHeaderText = new TextView(ctx);
        thinkHeaderText.setTextColor(pal.textSecondary);
        thinkHeaderText.setTextSize(13f);
        thinkHeaderText.setTypeface(null, Typeface.BOLD);
        thinkHeaderText.setSingleLine(true);
        thinkHeaderText.setFontFeatureSettings("tnum");
        hdr.addView(thinkHeaderText, new LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        thinkChevron = new ImageView(ctx);
        LayoutParams chLp = new LayoutParams(dp(15), dp(15));
        chLp.leftMargin = dp(4);
        hdr.addView(thinkChevron, chLp);

        hdr.setOnClickListener(v -> {
            userToggledThink = true;
            setThinkExpanded(!thinkExpanded);
        });
        thinkContainer.addView(hdr);

        // Single-pass TextView with drawn left rail (eliminates MATCH_PARENT sibling double-measure!)
        // Selectable ONLY when not actively streaming (prevents cursor-0 bringPointIntoView scroll hijack!)
        thinkBodyText = new TextView(ctx);
        thinkBodyText.setTextColor(pal.textSecondary);
        thinkBodyText.setTextSize(13.5f);
        thinkBodyText.setLineSpacing(dp(3), 1f);
        thinkBodyText.setPadding(dp(14), dp(2), 0, dp(2));
        thinkBodyText.setBackground(leftRailDrawable(pal.thinkLine, dp(2), dp(2)));
        thinkBodyText.setTextIsSelectable(!isLive);
        if (isLive) {
            thinkBodyText.setFocusable(false);
            thinkBodyText.setFocusableInTouchMode(false);
        }
        LayoutParams tbLp = new LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        tbLp.topMargin = dp(4);
        thinkContainer.addView(thinkBodyText, tbLp);

        // Live inline warning line inside thinking block (GONE during normal thinking)
        thinkWarnText = new TextView(ctx);
        thinkWarnText.setTextColor(pal.statusLoading);
        thinkWarnText.setTextSize(12f);
        thinkWarnText.setPadding(dp(14), dp(6), 0, dp(2));
        thinkWarnText.setVisibility(GONE);
        thinkContainer.addView(thinkWarnText, new LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        int idx = (prefillWrap != null) ? 1 : 0;
        addView(thinkContainer, idx, tcLp);
    }

    private void setThinkExpanded(boolean expanded) {
        if (thinkChevronInit && thinkExpanded == expanded) return;
        thinkExpanded = expanded;
        thinkChevronInit = true;
        if (thinkBodyText != null) {
            int vis = expanded ? VISIBLE : GONE;
            if (thinkBodyText.getVisibility() != vis) {
                thinkBodyText.setVisibility(vis);
            }
        }
        if (thinkChevron != null) {
            thinkChevron.setImageDrawable(Icons.of(
                    expanded ? Icons.Kind.CHEVRON_DOWN : Icons.Kind.CHEVRON_RIGHT,
                    pal.textSecondary, dp(15)));
        }
    }

    private void ensureAnswerContainer() {
        if (answerContainer != null) return;
        Context ctx = getContext();
        answerContainer = new LinearLayout(ctx);
        answerContainer.setOrientation(VERTICAL);
        addView(answerContainer, new LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        answerWarnText = new TextView(ctx);
        answerWarnText.setTextColor(pal.statusLoading);
        answerWarnText.setTextSize(12f);
        answerWarnText.setLineSpacing(dp(2), 1f);
        answerWarnText.setPadding(dp(11), dp(7), dp(11), dp(7));
        answerWarnText.setBackground(rounded(pal.surfacePill, pal.statusLoading, dp(1), 10));
        answerWarnText.setVisibility(GONE);
        LayoutParams awLp = new LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        awLp.topMargin = dp(8);
        addView(answerWarnText, awLp);
    }

    private void bindAlertCard(ChatStore.Message m, boolean hasThink, boolean thinkDone) {
        if (alertBox != null) {
            removeView(alertBox);
            alertBox = null;
        }
        int flags = m.stopFlags;
        boolean unclosed   = hasThink && !thinkDone;
        boolean thinkLoop  = (flags & (ChatStore.FLAG_THINK_LOOP_CLOSED | ChatStore.FLAG_LOOP_ABORTED)) != 0;
        boolean loopSeen   = (flags & ChatStore.FLAG_LOOP_ABORTED) != 0;
        boolean hitCtx     = (flags & ChatStore.FLAG_HIT_CTX_LIMIT) != 0;
        boolean hitMax     = (flags & ChatStore.FLAG_HIT_MAX_TOKENS) != 0;

        String msg = null;
        boolean warnTone = true;
        boolean offerLowerBudget = false;
        boolean offerRetrySame = false;
        boolean offerParams = false;
        boolean offerNewChat = false;

        if (unclosed) {
            if (thinkLoop && hitCtx) {
                msg = "思考过程中检测到疑似重复循环（未中断生成），最终达到本地 4096 上下文上限，未闭合内容保留在上方思考区。";
                offerNewChat = true;
                offerLowerBudget = (m.budget != 0);
                offerParams = true;
            } else if (thinkLoop && hitMax) {
                msg = "思考过程中检测到疑似重复循环（未中断生成），最终达到最大输出长度（Max Tokens），未闭合内容保留在上方思考区。";
                offerLowerBudget = (m.budget != 0);
                offerParams = true;
            } else if (thinkLoop && m.userStopped) {
                msg = "思考过程中检测到疑似重复循环（已手动停止），未闭合内容保留在上方思考区。";
                offerLowerBudget = (m.budget != 0);
                offerParams = true;
            } else if (thinkLoop) {
                msg = "思考过程中检测到疑似重复循环（未中断生成），未闭合内容保留在上方思考区。";
                offerLowerBudget = (m.budget != 0);
                offerParams = true;
            } else if (hitCtx) {
                msg = "已达到本地 4096 上下文上限，思考未能闭合，已保留在上方思考区。";
                offerNewChat = true;
                offerLowerBudget = (m.budget != 0);
            } else if (hitMax) {
                msg = "已达到最大输出长度（Max Tokens），思考仍未闭合。可降低思考档位或调大 Max Tokens 后重试。";
                offerLowerBudget = (m.budget != 0);
                offerParams = true;
            } else if (m.userStopped) {
                msg = "思考在闭合前已手动停止，以上为已生成的思考内容。";
                warnTone = false;
            } else {
                msg = "思考尚未闭合即结束输出，以上内容已保留在思考区。";
                offerLowerBudget = (m.budget != 0);
                offerParams = true;
            }
        } else if (loopSeen) {
            if (hitCtx) {
                msg = "输出过程中检测到疑似重复循环（未中断生成），并已达到本地 4096 上下文上限。建议新建对话或调整采样参数。";
                offerNewChat = true;
            } else if (hitMax) {
                msg = "输出过程中检测到疑似重复循环（未中断生成），并已达到当前 Max Tokens 上限。建议重新生成或调整采样参数。";
            } else if (m.userStopped) {
                msg = "输出过程中检测到疑似重复循环（已手动停止）。可重新生成或调整采样参数。";
            } else {
                msg = "输出过程中检测到疑似重复循环（未中断生成）。如结果受影响可重新生成或调整采样参数。";
            }
            offerRetrySame = true;
            offerParams = true;
        } else if (hitCtx) {
            msg = "已达到本地 4096 上下文上限，回复已截断。建议新建对话继续。";
            offerNewChat = true;
        } else if (hitMax) {
            msg = "已达到当前 Max Tokens 上限，回复可能未完全输出。";
            warnTone = false;
            offerParams = true;
        }

        if (msg == null) return;

        Context ctx = getContext();
        alertBox = new LinearLayout(ctx);
        alertBox.setOrientation(VERTICAL);
        alertBox.setPadding(dp(12), dp(10), dp(12), dp(10));
        alertBox.setBackground(rounded(pal.surfacePill, warnTone ? pal.statusLoading : pal.divider, dp(1), 12));

        TextView tv = new TextView(ctx);
        tv.setText(msg);
        tv.setTextColor(warnTone ? pal.statusLoading : pal.textSecondary);
        tv.setTextSize(12.5f);
        tv.setLineSpacing(dp(3), 1f);
        alertBox.addView(tv);

        if (alertActions != null && (offerLowerBudget || offerRetrySame || offerParams || offerNewChat)) {
            LinearLayout row = new LinearLayout(ctx);
            row.setOrientation(HORIZONTAL);
            LayoutParams rLp = new LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            rLp.topMargin = dp(8);
            if (offerLowerBudget) {
                row.addView(makeAlertPill("降低思考档位重试", alertActions::onRetryLowerBudget));
            }
            if (offerRetrySame) {
                row.addView(makeAlertPill("重新生成", alertActions::onRetrySame));
            }
            if (offerParams) {
                row.addView(makeAlertPill("调整参数", alertActions::onOpenParams));
            }
            if (offerNewChat) {
                row.addView(makeAlertPill("新建对话", alertActions::onNewChat));
            }
            alertBox.addView(row, rLp);
        }

        LayoutParams aLp = new LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        aLp.topMargin = dp(8);
        addView(alertBox, aLp);
    }

    private TextView makeAlertPill(String label, final Runnable action) {
        TextView btn = new TextView(getContext());
        btn.setText(label);
        btn.setTextColor(pal.textPrimary);
        btn.setTextSize(12f);
        btn.setTypeface(null, Typeface.BOLD);
        btn.setPadding(dp(11), dp(5), dp(11), dp(5));
        btn.setBackground(rounded(pal.bgElevated, pal.divider, dp(1), 99));
        btn.setOnClickListener(v -> { if (action != null) action.run(); });
        LayoutParams lp = new LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.rightMargin = dp(8);
        btn.setLayoutParams(lp);
        return btn;
    }

    /**
     * Update message rendering.
     * When isLive == true: uses zero-churn incremental text updates for 120Hz silky streaming!
     * When isLive == false: renders full structured Markdown (headings, lists, tables, code blocks + Copy).
     */
    public void bind(ChatStore.Message m, boolean isLive) {
        if (boundMsgId == null || !boundMsgId.equals(m.id)) {
            boundMsgId = m.id;
            liveThinkLoopSeen = false;
            liveAnswerLoopSeen = false;
            lastAnswerWarn = "";
        }

        // 1. Live Prefill Status & Speed Readout (visible while engine is prefilling prompt tokens!)
        if (isLive && m.inPrefill) {
            ensurePrefillSection();
            if (prefillWrap.getVisibility() != VISIBLE) prefillWrap.setVisibility(VISIBLE);
            double elapsedSec = m.prefillSec;
            if (m.prefillStartMs > 0L) {
                elapsedSec = Math.max(elapsedSec, (System.currentTimeMillis() - m.prefillStartMs) / 1000.0);
            }
            StringBuilder pb = new StringBuilder("读取上下文");
            if (m.prefillTotal > 0) {
                pb.append(" · ").append(m.prefillDone).append("/").append(m.prefillTotal).append(" tok");
            }
            pb.append(String.format(Locale.US, " · %.1fs", elapsedSec));
            if (m.prefillTps > 0.5) {
                pb.append(String.format(Locale.US, " · %.1f tok/s", m.prefillTps));
            }
            String pStr = pb.toString();
            if (!pStr.equals(lastPrefillText)) {
                lastPrefillText = pStr;
                prefillStatusText.setText(pStr);
            }
            float frac = (m.prefillTotal > 0) ? Math.max(0.03f, Math.min(1f, (float) m.prefillDone / (float) m.prefillTotal)) : 0.05f;
            if (Math.abs(frac - lastPrefillFrac) > 0.01f && prefillBarFill != null && prefillBarFill.getParent() instanceof LinearLayout) {
                lastPrefillFrac = frac;
                LinearLayout track = (LinearLayout) prefillBarFill.getParent();
                ((LayoutParams) prefillBarFill.getLayoutParams()).weight = frac;
                ((LayoutParams) track.getChildAt(1).getLayoutParams()).weight = Math.max(0.001f, 1f - frac);
                track.requestLayout();
            }
        } else if (prefillWrap != null && prefillWrap.getVisibility() != GONE) {
            prefillWrap.setVisibility(GONE);
        }

        String[] sp = ChatStore.splitThink(m.content, m.thinkUsed);
        boolean hasThink = "1".equals(sp[0]);
        boolean thinkDone = "1".equals(sp[1]);
        String thinkText = sp[2];
        String answerText = sp[3];

        // Hide empty thinking section while prefill is still actively running
        boolean showThink = hasThink && (!thinkText.isEmpty() || (isLive && !m.inPrefill));
        if (showThink) {
            ensureThinkSection(isLive);
            if (thinkContainer.getVisibility() != VISIBLE) thinkContainer.setVisibility(VISIBLE);

            double thinkTps = (m.thinkSec > 0.12 && m.thinkToks > 0) ? ((double) m.thinkToks / m.thinkSec) : 0.0;
            boolean overBudgetLive = (!thinkDone && isLive && m.budget > 0 && m.thinkToks > m.budget);
            boolean unclosedDone = (!thinkDone && !isLive);
            boolean loopClosed = (m.stopFlags & ChatStore.FLAG_THINK_LOOP_CLOSED) != 0;
            boolean budgetClosed = m.thinkForced || (m.stopFlags & ChatStore.FLAG_THINK_FORCED) != 0;

            StringBuilder hdr = new StringBuilder();
            if (!thinkDone && isLive) {
                hdr.append("思考中");
                if (m.thinkSec > 0.05) {
                    hdr.append(String.format(Locale.US, " · %.1fs", m.thinkSec));
                }
                if (thinkTps > 0.1) {
                    hdr.append(String.format(Locale.US, " · %.1f tok/s", thinkTps));
                }
                if (overBudgetLive) {
                    hdr.append(" · 超预设");
                }
            } else if (unclosedDone) {
                hdr.append("思考未闭合");
                if (m.thinkSec > 0.05) {
                    hdr.append(String.format(Locale.US, " · %.1f 秒", m.thinkSec));
                }
                if (thinkTps > 0.1) {
                    hdr.append(String.format(Locale.US, " · %.1f tok/s", thinkTps));
                }
            } else {
                hdr.append("已思考");
                if (m.thinkSec > 0.05) {
                    hdr.append(String.format(Locale.US, " %.1f 秒", m.thinkSec));
                }
                if (thinkTps > 0.1) {
                    hdr.append(String.format(Locale.US, " · %.1f tok/s", thinkTps));
                }
                if (budgetClosed && loopClosed) {
                    hdr.append("（达预设上限 · 曾检测到重复）");
                } else if (budgetClosed) {
                    hdr.append("（达预设上限）");
                } else if (loopClosed) {
                    hdr.append("（曾检测到重复）");
                }
            }
            String hdrStr = hdr.toString();
            if (!hdrStr.equals(lastHeaderText)) {
                lastHeaderText = hdrStr;
                thinkHeaderText.setText(hdrStr);
            }
            int hdrColor = (overBudgetLive || unclosedDone) ? pal.statusLoading : pal.textSecondary;
            if (hdrColor != lastHeaderColor) {
                lastHeaderColor = hdrColor;
                thinkHeaderText.setTextColor(hdrColor);
            }

            boolean thinkChanged = !thinkText.equals(lastThinkText);
            if (thinkChanged) {
                if (isLive && !lastThinkText.isEmpty() && thinkText.startsWith(lastThinkText)) {
                    thinkBodyText.append(thinkText.substring(lastThinkText.length()));
                } else {
                    thinkBodyText.setText(thinkText);
                }
                lastThinkText = thinkText;
            }

            // Live anomaly hint inside thinking area (non-blocking)
            String liveWarn = "";
            if (!thinkDone && isLive) {
                if (!liveThinkLoopSeen && thinkChanged && ChatStore.detectLiveLoopHint(thinkText)) {
                    liveThinkLoopSeen = true;
                    m.stopFlags |= ChatStore.FLAG_THINK_LOOP_CLOSED;
                }
                if (liveThinkLoopSeen) {
                    liveWarn = "提示：思考疑似陷入重复循环，仍在继续生成，可随时点击停止。";
                } else if (overBudgetLive) {
                    liveWarn = "提示：思考已超出预设上限但尚未闭合，继续保留在思考区输出…";
                } else if (m.budget < 0 && m.thinkToks >= 1536) {
                    liveWarn = "提示：思考已较长，如怀疑陷入发散可随时点击停止或切换更低档位。";
                }
            }
            if (!liveWarn.equals(lastThinkWarn)) {
                lastThinkWarn = liveWarn;
                if (liveWarn.isEmpty()) {
                    thinkWarnText.setVisibility(GONE);
                } else {
                    thinkWarnText.setText(liveWarn);
                    thinkWarnText.setVisibility(VISIBLE);
                }
            }

            // Keep unclosed thinking EXPANDED (both while live AND if generation ends unclosed!)
            if (!userToggledThink) {
                setThinkExpanded(!thinkDone);
            }
        } else if (thinkContainer != null && thinkContainer.getVisibility() != GONE) {
            thinkContainer.setVisibility(GONE);
        }

        ensureAnswerContainer();
        boolean ansChanged = !answerText.equals(lastAnswerText);
        if (!answerText.isEmpty()) {
            if (placeholderText != null && placeholderText.getVisibility() != GONE) {
                placeholderText.setVisibility(GONE);
            }
            if (isLive) {
                blocksFinalizedSelectable = false;
                if (alertBox != null) { removeView(alertBox); alertBox = null; }
                if (ansChanged) {
                    lastAnswerText = answerText;
                    syncMarkdownBlocks(parseMarkdownBlocks(answerText), false);
                }
                if (!liveAnswerLoopSeen && ansChanged && ChatStore.detectLiveLoopHint(answerText)) {
                    liveAnswerLoopSeen = true;
                    m.stopFlags |= ChatStore.FLAG_LOOP_ABORTED;
                }
            } else if (!blocksFinalizedSelectable || ansChanged) {
                blocksFinalizedSelectable = true;
                lastAnswerText = answerText;
                // Rebuild once cleanly with selectable = true when finished
                blockSlots.clear();
                answerContainer.removeAllViews();
                placeholderText = null;
                syncMarkdownBlocks(parseMarkdownBlocks(answerText), true);
            }
        } else if (isLive && !hasThink && !m.inPrefill) {
            blocksFinalizedSelectable = false;
            if (alertBox != null) { removeView(alertBox); alertBox = null; }
            if (!blockSlots.isEmpty()) {
                blockSlots.clear();
                answerContainer.removeAllViews();
                placeholderText = null;
            }
            if (placeholderText == null) {
                placeholderText = makeBodyTextView(false);
                placeholderText.setTextColor(pal.textMuted);
                placeholderText.setText("正在生成…");
                answerContainer.addView(placeholderText);
            } else if (placeholderText.getVisibility() != VISIBLE) {
                placeholderText.setVisibility(VISIBLE);
            }
            lastAnswerText = "";
        } else {
            if (placeholderText != null && placeholderText.getVisibility() != GONE) {
                placeholderText.setVisibility(GONE);
            }
            if (!blockSlots.isEmpty()) {
                blockSlots.clear();
                answerContainer.removeAllViews();
                placeholderText = null;
            }
            lastAnswerText = "";
        }

        String liveAnsWarn = (isLive && !answerText.isEmpty() && liveAnswerLoopSeen)
                ? "提示：检测到输出疑似陷入重复循环，仍在继续生成，可随时点击停止。"
                : "";
        if (!liveAnsWarn.equals(lastAnswerWarn)
                || (liveAnsWarn.isEmpty() && answerWarnText.getVisibility() != GONE)) {
            lastAnswerWarn = liveAnsWarn;
            if (liveAnsWarn.isEmpty()) {
                answerWarnText.setVisibility(GONE);
            } else {
                answerWarnText.setText(liveAnsWarn);
                answerWarnText.setVisibility(VISIBLE);
            }
        }

        if (!isLive) {
            bindAlertCard(m, hasThink, thinkDone);
        }
    }

    private TextView makeBodyTextView() {
        return makeBodyTextView(true);
    }

    private TextView makeBodyTextView(boolean selectable) {
        TextView tv = new TextView(getContext());
        tv.setTextColor(pal.textPrimary);
        tv.setTextSize(15.5f);
        tv.setLineSpacing(dp(5), 1f);
        tv.setTextIsSelectable(selectable);
        if (!selectable) {
            tv.setFocusable(false);
            tv.setFocusableInTouchMode(false);
        }
        return tv;
    }

    /**
     * Real-time diffing Markdown renderer: reuses existing completed block views untouched
     * and updates only the actively growing block (Heading, Code Block, Paragraph, List, Table) in place!
     */
    private void syncMarkdownBlocks(List<MdBlock> blocks, boolean selectable) {
        int count = blocks.size();
        for (int i = 0; i < count; i++) {
            MdBlock blk = blocks.get(i);
            if (i < blockSlots.size()) {
                BlockSlot slot = blockSlots.get(i);
                if (slot.type == blk.type && slot.level == blk.level) {
                    if (slot.raw.equals(blk.raw)) {
                        continue; // Unchanged block -> 0 work, 0 flicker!
                    }
                    if (blk.type == BLK_CODE && slot.bodyTv != null) {
                        slot.raw = blk.raw;
                        slot.langHolder[0] = blk.lang;
                        slot.codeHolder[0] = blk.text;
                        if (slot.langTv != null) {
                            String l = blk.lang.isEmpty() ? "code" : blk.lang;
                            if (!l.contentEquals(slot.langTv.getText())) slot.langTv.setText(l);
                        }
                        boolean canPrev = artifactHandler != null && isPreviewableArtifact(blk.lang, blk.text);
                        if (slot.previewBtn != null) {
                            slot.previewBtn.setVisibility(canPrev ? VISIBLE : GONE);
                        }
                        if (slot.bottomPreviewBar != null) {
                            slot.bottomPreviewBar.setVisibility((canPrev && countLines(blk.text) >= 8) ? VISIBLE : GONE);
                        }
                        slot.bodyTv.setText(highlightCode(blk.text, blk.lang));
                        continue;
                    }
                    if ((blk.type == BLK_HEADING || blk.type == BLK_PARA || blk.type == BLK_QUOTE) && slot.bodyTv != null) {
                        slot.raw = blk.raw;
                        slot.bodyTv.setText(formatInline(blk.text));
                        continue;
                    }
                    if (blk.type == BLK_TABLE && slot.tableLayout != null) {
                        slot.raw = blk.raw;
                        populateTableLayout(slot, blk.rows, selectable);
                        continue;
                    }
                    // List changed -> replace just this single slot view cleanly
                    BlockSlot rebuilt = buildBlockSlot(blk, i > 0, selectable);
                    int childIdx = answerContainer.indexOfChild(slot.root);
                    if (childIdx >= 0) {
                        answerContainer.removeViewAt(childIdx);
                        answerContainer.addView(rebuilt.root, childIdx);
                    } else {
                        answerContainer.addView(rebuilt.root);
                    }
                    blockSlots.set(i, rebuilt);
                    continue;
                }
                // Structural type changed from i onward -> remove stale tail slots
                while (blockSlots.size() > i) {
                    BlockSlot stale = blockSlots.remove(blockSlots.size() - 1);
                    answerContainer.removeView(stale.root);
                }
            }
            BlockSlot created = buildBlockSlot(blk, i > 0, selectable);
            blockSlots.add(created);
            answerContainer.addView(created.root);
        }
        while (blockSlots.size() > count) {
            BlockSlot stale = blockSlots.remove(blockSlots.size() - 1);
            answerContainer.removeView(stale.root);
        }
    }

    /** Full line-based Markdown block parser: supports H1..H6, indented/tilde/backtick fences (even unclosed while streaming!), tables, quotes, lists, HR, paragraphs. */
    private List<MdBlock> parseMarkdownBlocks(String src) {
        List<MdBlock> out = new ArrayList<>();
        if (src == null || src.isEmpty()) return out;
        String norm = src.replace("\r\n", "\n").replace('\r', '\n');
        String[] lines = norm.split("\n", -1);
        int i = 0;
        int n = lines.length;

        while (i < n) {
            String ln = lines[i];
            String tr = ln.trim();
            if (tr.isEmpty()) { i++; continue; }

            // 1. Fenced code block (``` or ~~~, supports leading spaces inside lists & unclosed streaming fences!)
            char fenceCh = detectFenceChar(tr);
            if (fenceCh != 0) {
                int fenceLen = countLeadingChar(tr, fenceCh);
                String afterFence = tr.substring(fenceLen).trim();
                String lang = afterFence;
                int spIdx = lang.indexOf(' ');
                if (spIdx > 0) lang = lang.substring(0, spIdx);
                if (lang.length() > 24) lang = lang.substring(0, 24);
                i++;
                StringBuilder code = new StringBuilder();
                while (i < n) {
                    String cl = lines[i];
                    String ctr = cl.trim();
                    if (isClosingFence(ctr, fenceCh, fenceLen)) {
                        i++;
                        break;
                    }
                    if (code.length() > 0) code.append('\n');
                    code.append(cl);
                    i++;
                }
                MdBlock b = new MdBlock();
                b.type = BLK_CODE;
                b.lang = lang.isEmpty() ? "code" : lang;
                b.text = code.toString();
                b.raw = "C:" + b.lang + "\n" + b.text;
                out.add(b);
                continue;
            }

            // 2. ATX Heading (# .. ######, supports optional leading spaces, H2+ without space, trailing ###)
            int hLvl = detectHeadingLevel(tr);
            if (hLvl > 0) {
                String hText = stripHeadingDecor(tr, hLvl);
                MdBlock b = new MdBlock();
                b.type = BLK_HEADING;
                b.level = hLvl;
                b.text = hText;
                b.raw = "H" + hLvl + ":" + hText;
                out.add(b);
                i++;
                continue;
            }

            // 3. Horizontal rule
            if (isHorizontalRule(tr)) {
                MdBlock b = new MdBlock();
                b.type = BLK_HR;
                b.raw = "HR";
                out.add(b);
                i++;
                continue;
            }

            // 4. Markdown table
            if (ln.contains("|") && i + 1 < n && isTableSep(lines[i + 1])) {
                List<String[]> rows = new ArrayList<>();
                StringBuilder raw = new StringBuilder("T:");
                rows.add(splitTableRow(ln));
                raw.append(ln).append('\n');
                i += 2;
                while (i < n && lines[i].contains("|") && !lines[i].trim().isEmpty()) {
                    rows.add(splitTableRow(lines[i]));
                    raw.append(lines[i]).append('\n');
                    i++;
                }
                MdBlock b = new MdBlock();
                b.type = BLK_TABLE;
                b.rows = rows;
                b.raw = raw.toString();
                out.add(b);
                continue;
            }

            // 5. Blockquote
            if (tr.startsWith(">")) {
                StringBuilder qb = new StringBuilder();
                while (i < n && lines[i].trim().startsWith(">")) {
                    String qln = lines[i].trim().substring(1);
                    if (qln.startsWith(" ")) qln = qln.substring(1);
                    if (qb.length() > 0) qb.append('\n');
                    qb.append(qln);
                    i++;
                }
                MdBlock b = new MdBlock();
                b.type = BLK_QUOTE;
                b.text = qb.toString();
                b.raw = "Q:" + b.text;
                out.add(b);
                continue;
            }

            // 6. Unordered list
            if (isBulletLine(ln)) {
                List<String[]> items = new ArrayList<>();
                StringBuilder raw = new StringBuilder("UL:");
                while (i < n && isBulletLine(lines[i])) {
                    String item = lines[i].replaceFirst("^\\s*[-*+]\\s+", "");
                    items.add(new String[]{"•", item});
                    raw.append(item).append('\n');
                    i++;
                }
                MdBlock b = new MdBlock();
                b.type = BLK_LIST;
                b.rows = items;
                b.raw = raw.toString();
                out.add(b);
                continue;
            }

            // 7. Ordered list
            if (isOrderedLine(ln)) {
                List<String[]> items = new ArrayList<>();
                StringBuilder raw = new StringBuilder("OL:");
                while (i < n && isOrderedLine(lines[i])) {
                    String t = lines[i].trim();
                    int dot = t.indexOf('.');
                    String num = t.substring(0, dot + 1);
                    String item = t.substring(dot + 1).trim();
                    items.add(new String[]{num, item});
                    raw.append(num).append(item).append('\n');
                    i++;
                }
                MdBlock b = new MdBlock();
                b.type = BLK_LIST;
                b.rows = items;
                b.raw = raw.toString();
                out.add(b);
                continue;
            }

            // 8. Regular paragraph (stops cleanly before any block-level opener!)
            StringBuilder pb = new StringBuilder();
            while (i < n && !lines[i].trim().isEmpty()) {
                String cl = lines[i];
                String ct = cl.trim();
                if (detectFenceChar(ct) != 0 || detectHeadingLevel(ct) > 0
                        || isBulletLine(cl) || isOrderedLine(cl)
                        || ct.startsWith(">") || isHorizontalRule(ct)) break;
                if (cl.contains("|") && i + 1 < n && isTableSep(lines[i + 1])) break;
                if (pb.length() > 0) pb.append('\n');
                pb.append(cl);
                i++;
            }
            if (pb.length() > 0) {
                MdBlock b = new MdBlock();
                b.type = BLK_PARA;
                b.text = pb.toString();
                b.raw = "P:" + b.text;
                out.add(b);
            }
        }
        return out;
    }

    private BlockSlot buildBlockSlot(MdBlock blk, boolean hasPrev, boolean selectable) {
        BlockSlot slot = new BlockSlot();
        slot.type = blk.type;
        slot.level = blk.level;
        slot.raw = blk.raw;
        Context ctx = getContext();

        if (blk.type == BLK_HEADING) {
            LinearLayout hWrap = new LinearLayout(ctx);
            hWrap.setOrientation(VERTICAL);
            TextView h = makeBodyTextView(selectable);
            h.setTypeface(null, Typeface.BOLD);
            float sp = blk.level == 1 ? 21.5f : blk.level == 2 ? 19f : blk.level == 3 ? 17.5f : blk.level == 4 ? 16f : 15f;
            h.setTextSize(sp);
            h.setTextColor(blk.level >= 5 ? pal.textSecondary : pal.textPrimary);
            h.setLineSpacing(dp(4), 1f);
            h.setText(formatInline(blk.text));
            hWrap.addView(h, new LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
            if (blk.level <= 2) {
                View rule = new View(ctx);
                rule.setBackgroundColor(pal.divider);
                LayoutParams rLp = new LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1));
                rLp.topMargin = dp(5);
                hWrap.addView(rule, rLp);
            }
            LayoutParams lp = new LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            lp.topMargin = dp(hasPrev ? (blk.level <= 2 ? 14 : 10) : 2);
            lp.bottomMargin = dp(6);
            hWrap.setLayoutParams(lp);
            slot.root = hWrap;
            slot.bodyTv = h;
            return slot;
        }

        if (blk.type == BLK_CODE) {
            slot.langHolder[0] = blk.lang;
            slot.codeHolder[0] = blk.text;
            boolean canPrev = artifactHandler != null && isPreviewableArtifact(blk.lang, blk.text);
            LinearLayout box = new LinearLayout(ctx);
            box.setOrientation(VERTICAL);
            box.setBackground(rounded(pal.surfaceCode, pal.divider, dp(1), 12));
            box.setClipToOutline(true);

            LinearLayout hdr = new LinearLayout(ctx);
            hdr.setOrientation(HORIZONTAL);
            hdr.setGravity(Gravity.CENTER_VERTICAL);
            hdr.setBackgroundColor(pal.codeHeader);
            hdr.setPadding(dp(12), dp(7), dp(10), dp(7));

            TextView langTv = new TextView(ctx);
            langTv.setText(blk.lang);
            langTv.setTextColor(pal.textSecondary);
            langTv.setTextSize(12f);
            langTv.setTypeface(Typeface.MONOSPACE);
            hdr.addView(langTv, new LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

            LinearLayout previewBtn = new LinearLayout(ctx);
            previewBtn.setOrientation(HORIZONTAL);
            previewBtn.setGravity(Gravity.CENTER_VERTICAL);
            previewBtn.setPadding(dp(9), dp(3), dp(10), dp(3));
            previewBtn.setBackground(rounded(pal.accentBg, 0, 0, 99));
            ImageView pvIc = new ImageView(ctx);
            pvIc.setImageDrawable(Icons.of(Icons.Kind.PLAY, pal.accentFg, dp(11)));
            LayoutParams pvIcLp = new LayoutParams(dp(11), dp(11));
            pvIcLp.rightMargin = dp(4);
            previewBtn.addView(pvIc, pvIcLp);
            TextView pvTv = new TextView(ctx);
            pvTv.setText("预览");
            pvTv.setTextColor(pal.accentFg);
            pvTv.setTextSize(12f);
            pvTv.setTypeface(null, Typeface.BOLD);
            previewBtn.addView(pvTv);
            previewBtn.setOnClickListener(v -> {
                if (artifactHandler != null) artifactHandler.onPreviewArtifact(slot.langHolder[0], slot.codeHolder[0]);
            });
            previewBtn.setVisibility(canPrev ? VISIBLE : GONE);
            LayoutParams pvLp = new LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            pvLp.rightMargin = dp(6);
            hdr.addView(previewBtn, pvLp);

            LinearLayout cpBtn = new LinearLayout(ctx);
            cpBtn.setOrientation(HORIZONTAL);
            cpBtn.setGravity(Gravity.CENTER_VERTICAL);
            cpBtn.setPadding(dp(8), dp(3), dp(8), dp(3));
            ImageView cpIc = new ImageView(ctx);
            cpIc.setImageDrawable(Icons.of(Icons.Kind.COPY, pal.textSecondary, dp(13)));
            LayoutParams icLp = new LayoutParams(dp(13), dp(13));
            icLp.rightMargin = dp(4);
            cpBtn.addView(cpIc, icLp);
            TextView cpTv = new TextView(ctx);
            cpTv.setText("复制");
            cpTv.setTextColor(pal.textSecondary);
            cpTv.setTextSize(12f);
            cpBtn.addView(cpTv);
            cpBtn.setOnClickListener(v -> {
                if (copyHandler != null) copyHandler.onCopy(slot.codeHolder[0]);
                cpIc.setImageDrawable(Icons.of(Icons.Kind.CHECK, pal.statusReady, dp(13)));
                cpTv.setText("已复制");
                cpTv.setTextColor(pal.statusReady);
                cpBtn.postDelayed(() -> {
                    cpIc.setImageDrawable(Icons.of(Icons.Kind.COPY, pal.textSecondary, dp(13)));
                    cpTv.setText("复制");
                    cpTv.setTextColor(pal.textSecondary);
                }, 1500);
            });
            hdr.addView(cpBtn);
            box.addView(hdr);

            NestedHorizontalScrollView hsv = new NestedHorizontalScrollView(ctx, !selectable);
            hsv.setHorizontalScrollBarEnabled(false);
            if (!selectable) {
                hsv.setFocusable(false);
                hsv.setFocusableInTouchMode(false);
            }
            TextView codeTv = new TextView(ctx);
            codeTv.setText(highlightCode(blk.text, blk.lang));
            codeTv.setTextColor(pal.textPrimary);
            codeTv.setTextSize(12.8f);
            codeTv.setTypeface(Typeface.MONOSPACE);
            codeTv.setLineSpacing(dp(3), 1f);
            codeTv.setPadding(dp(12), dp(10), dp(12), dp(12));
            codeTv.setTextIsSelectable(selectable);
            if (!selectable) {
                codeTv.setFocusable(false);
                codeTv.setFocusableInTouchMode(false);
            }
            hsv.addView(codeTv);
            box.addView(hsv);

            LinearLayout bottomPreviewBar = new LinearLayout(ctx);
            bottomPreviewBar.setOrientation(VERTICAL);
            View bDiv = new View(ctx);
            bDiv.setBackgroundColor(pal.divider);
            bottomPreviewBar.addView(bDiv, new LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1)));
            LinearLayout bRow = new LinearLayout(ctx);
            bRow.setOrientation(HORIZONTAL);
            bRow.setGravity(Gravity.CENTER_VERTICAL);
            bRow.setBackgroundColor(pal.codeHeader);
            bRow.setPadding(dp(12), dp(8), dp(12), dp(8));
            ImageView bpIc = new ImageView(ctx);
            bpIc.setImageDrawable(Icons.of(Icons.Kind.PLAY, pal.textPrimary, dp(12)));
            LayoutParams bpIcLp = new LayoutParams(dp(12), dp(12));
            bpIcLp.rightMargin = dp(6);
            bRow.addView(bpIc, bpIcLp);
            TextView bpTitle = new TextView(ctx);
            bpTitle.setText("打开 HTML/SVG 实时预览");
            bpTitle.setTextColor(pal.textPrimary);
            bpTitle.setTextSize(12.5f);
            bpTitle.setTypeface(null, Typeface.BOLD);
            bRow.addView(bpTitle, new LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
            TextView bpTag = new TextView(ctx);
            bpTag.setText("离线沙箱 →");
            bpTag.setTextColor(pal.textMuted);
            bpTag.setTextSize(11.5f);
            bRow.addView(bpTag);
            bottomPreviewBar.addView(bRow);
            bottomPreviewBar.setOnClickListener(v -> {
                if (artifactHandler != null) artifactHandler.onPreviewArtifact(slot.langHolder[0], slot.codeHolder[0]);
            });
            bottomPreviewBar.setVisibility((canPrev && countLines(blk.text) >= 8) ? VISIBLE : GONE);
            box.addView(bottomPreviewBar);

            LayoutParams lp = new LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            lp.topMargin = dp(hasPrev ? 6 : 2);
            lp.bottomMargin = dp(10);
            box.setLayoutParams(lp);
            slot.root = box;
            slot.langTv = langTv;
            slot.bodyTv = codeTv;
            slot.previewBtn = previewBtn;
            slot.bottomPreviewBar = bottomPreviewBar;
            return slot;
        }

        if (blk.type == BLK_HR) {
            View hr = new View(ctx);
            hr.setBackgroundColor(pal.divider);
            LayoutParams lp = new LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1));
            lp.topMargin = dp(10);
            lp.bottomMargin = dp(10);
            hr.setLayoutParams(lp);
            slot.root = hr;
            return slot;
        }

        if (blk.type == BLK_TABLE) {
            NestedHorizontalScrollView hsv = new NestedHorizontalScrollView(ctx, !selectable);
            hsv.setBackground(rounded(pal.surfaceCode, pal.divider, dp(1), 10));
            hsv.setHorizontalScrollBarEnabled(true);
            hsv.setScrollbarFadingEnabled(true);
            if (!selectable) {
                hsv.setFocusable(false);
                hsv.setFocusableInTouchMode(false);
            }
            TableLayout tbl = new TableLayout(ctx);
            hsv.addView(tbl);
            LayoutParams lp = new LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            lp.topMargin = dp(4);
            lp.bottomMargin = dp(10);
            hsv.setLayoutParams(lp);
            slot.root = hsv;
            slot.tableLayout = tbl;
            slot.tableCols = 0;
            populateTableLayout(slot, blk.rows, selectable);
            return slot;
        }

        if (blk.type == BLK_QUOTE) {
            TextView qt = makeBodyTextView(selectable);
            qt.setTextColor(pal.textSecondary);
            qt.setPadding(dp(14), dp(2), 0, dp(2));
            qt.setBackground(leftRailDrawable(pal.thinkLine, dp(3), dp(1)));
            qt.setText(formatInline(blk.text));
            LayoutParams lp = new LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            lp.topMargin = dp(4);
            lp.bottomMargin = dp(8);
            qt.setLayoutParams(lp);
            slot.root = qt;
            slot.bodyTv = qt;
            return slot;
        }

        if (blk.type == BLK_LIST) {
            LinearLayout list = new LinearLayout(ctx);
            list.setOrientation(VERTICAL);
            if (blk.rows != null) {
                for (String[] it : blk.rows) {
                    addListItem(list, it[0], it[1], selectable);
                }
            }
            LayoutParams lp = new LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            lp.bottomMargin = dp(6);
            list.setLayoutParams(lp);
            slot.root = list;
            return slot;
        }

        // BLK_PARA
        TextView tv = makeBodyTextView(selectable);
        tv.setText(formatInline(blk.text));
        LayoutParams lp = new LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.bottomMargin = dp(8);
        tv.setLayoutParams(lp);
        slot.root = tv;
        slot.bodyTv = tv;
        return slot;
    }

    private static char detectFenceChar(String trimmed) {
        if (trimmed.startsWith("```")) return '`';
        if (trimmed.startsWith("~~~")) return '~';
        return 0;
    }

    private static int countLeadingChar(String s, char c) {
        int i = 0;
        while (i < s.length() && s.charAt(i) == c) i++;
        return i;
    }

    private static boolean isClosingFence(String trimmed, char fenceCh, int minLen) {
        if (trimmed.length() < minLen) return false;
        int n = countLeadingChar(trimmed, fenceCh);
        return n >= minLen && n == trimmed.length();
    }

    private static int detectHeadingLevel(String trimmed) {
        if (trimmed.isEmpty() || trimmed.charAt(0) != '#') return 0;
        int lvl = 0;
        while (lvl < 6 && lvl < trimmed.length() && trimmed.charAt(lvl) == '#') lvl++;
        if (lvl == 0 || lvl >= trimmed.length()) return 0;
        char next = trimmed.charAt(lvl);
        if (next == ' ' || next == '\t') return lvl;
        // Also support Chinese LLM style "##标题" / "###总结" (lvl >= 2, avoiding single-# #include/#tag)
        if (lvl >= 2 && next != '#') return lvl;
        return 0;
    }

    private static String stripHeadingDecor(String trimmed, int lvl) {
        String s = trimmed.substring(lvl).trim();
        // Strip optional closing ATX hashes ("## Title ##")
        int end = s.length();
        while (end > 0 && s.charAt(end - 1) == '#') end--;
        if (end < s.length() && end > 0 && s.charAt(end - 1) == ' ') {
            s = s.substring(0, end).trim();
        }
        return s;
    }

    private static boolean isHorizontalRule(String tr) {
        if (tr.length() < 3) return false;
        char ch = tr.charAt(0);
        if (ch != '-' && ch != '*' && ch != '_') return false;
        int cnt = 0;
        for (int i = 0; i < tr.length(); i++) {
            char c = tr.charAt(i);
            if (c == ch) cnt++;
            else if (c != ' ') return false;
        }
        return cnt >= 3;
    }

    private void addListItem(LinearLayout list, String marker, String text, boolean selectable) {
        LinearLayout row = new LinearLayout(getContext());
        row.setOrientation(HORIZONTAL);
        TextView mk = makeBodyTextView(false);
        mk.setText(marker);
        mk.setTextColor(pal.textSecondary);
        LayoutParams mkLp = new LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        mkLp.leftMargin = dp(4);
        mkLp.rightMargin = dp(8);
        row.addView(mk, mkLp);

        TextView body = makeBodyTextView(selectable);
        body.setText(formatInline(text));
        row.addView(body, new LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        LayoutParams rLp = new LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        rLp.bottomMargin = dp(3);
        list.addView(row, rLp);
    }

    private TextView createTableCell(Context ctx, boolean isHeader, boolean selectable) {
        TextView tv = new TextView(ctx);
        tv.setTextColor(pal.textPrimary);
        tv.setTextSize(13f);
        if (isHeader) tv.setTypeface(null, Typeface.BOLD);
        tv.setPadding(dp(11), dp(8), dp(11), dp(8));
        tv.setTextIsSelectable(selectable);
        if (!selectable) {
            tv.setFocusable(false);
            tv.setFocusableInTouchMode(false);
        }
        return tv;
    }

    /**
     * Incrementally updates TableLayout rows & cells in-place while preserving the outer
     * NestedHorizontalScrollView and user horizontal scrollX across streaming tokens.
     */
    private void populateTableLayout(BlockSlot slot, List<String[]> rows, boolean selectable) {
        if (slot.tableLayout == null || rows == null || rows.isEmpty()) return;
        int cols = rows.get(0).length;
        if (cols <= 0) return;

        if (slot.tableCols != cols) {
            slot.tableLayout.removeAllViews();
            slot.tableRows.clear();
            slot.tableDividers.clear();
            slot.tableCellRaw.clear();
            slot.tableCellViews.clear();
            slot.tableCols = cols;
        }

        while (slot.tableRows.size() > rows.size()) {
            int last = slot.tableRows.size() - 1;
            slot.tableLayout.removeView(slot.tableRows.remove(last));
            if (!slot.tableDividers.isEmpty()) {
                slot.tableLayout.removeView(slot.tableDividers.remove(slot.tableDividers.size() - 1));
            }
            slot.tableCellRaw.remove(last);
            slot.tableCellViews.remove(last);
        }

        Context ctx = getContext();
        int existing = slot.tableRows.size();
        for (int r = 0; r < rows.size(); r++) {
            String[] cells = rows.get(r);
            if (r < existing) {
                String[] prevRaw = slot.tableCellRaw.get(r);
                TextView[] prevViews = slot.tableCellViews.get(r);
                for (int c = 0; c < cols; c++) {
                    String val = c < cells.length ? cells[c] : "";
                    if (!val.equals(prevRaw[c])) {
                        prevRaw[c] = val;
                        prevViews[c].setText(formatInline(val));
                    }
                }
            } else {
                if (r > 0) {
                    View sep = new View(ctx);
                    sep.setBackgroundColor(pal.divider);
                    slot.tableLayout.addView(sep, new TableLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1)));
                    slot.tableDividers.add(sep);
                }
                TableRow tr = new TableRow(ctx);
                if (r == 0) tr.setBackgroundColor(pal.codeHeader);
                String[] rawArr = new String[cols];
                TextView[] tvArr = new TextView[cols];
                for (int c = 0; c < cols; c++) {
                    String val = c < cells.length ? cells[c] : "";
                    TextView tv = createTableCell(ctx, r == 0, selectable);
                    tv.setText(formatInline(val));
                    tr.addView(tv);
                    rawArr[c] = val;
                    tvArr[c] = tv;
                }
                slot.tableLayout.addView(tr);
                slot.tableRows.add(tr);
                slot.tableCellRaw.add(rawArr);
                slot.tableCellViews.add(tvArr);
            }
        }
    }

    /** Ultra-fast single-pass O(n) syntax highlighter for fenced code blocks (zero regex, <0.2ms). */
    private CharSequence highlightCode(String code, String lang) {
        if (code == null || code.isEmpty()) return "";
        SpannableStringBuilder sb = new SpannableStringBuilder(code);
        int n = code.length();
        if (n > 16000) return sb; // guard against huge dumps
        int cComment = pal.textMuted;
        int cString  = pal.dark ? 0xFFA5D6A7 : 0xFF1B7F3A;
        int cKeyword = pal.dark ? 0xFF93C5FD : 0xFF1D4ED8;
        int cNumber  = pal.dark ? 0xFFFDBA74 : 0xFFB45309;
        boolean hashComment = "py".equalsIgnoreCase(lang) || "python".equalsIgnoreCase(lang)
                || "sh".equalsIgnoreCase(lang) || "bash".equalsIgnoreCase(lang)
                || "yaml".equalsIgnoreCase(lang) || "yml".equalsIgnoreCase(lang)
                || "rb".equalsIgnoreCase(lang) || "r".equalsIgnoreCase(lang);

        int i = 0;
        while (i < n) {
            char c = code.charAt(i);
            // Line comment // or #
            if ((c == '/' && i + 1 < n && code.charAt(i + 1) == '/') || (hashComment && c == '#')) {
                int end = code.indexOf('\n', i);
                if (end < 0) end = n;
                sb.setSpan(new ForegroundColorSpan(cComment), i, end, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                sb.setSpan(new StyleSpan(Typeface.ITALIC), i, end, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                i = end;
                continue;
            }
            // Block comment /* ... */
            if (c == '/' && i + 1 < n && code.charAt(i + 1) == '*') {
                int end = code.indexOf("*/", i + 2);
                end = (end < 0) ? n : end + 2;
                sb.setSpan(new ForegroundColorSpan(cComment), i, end, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                sb.setSpan(new StyleSpan(Typeface.ITALIC), i, end, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                i = end;
                continue;
            }
            // Quoted string "..." or '...'
            if (c == '"' || c == '\'') {
                int j = i + 1;
                while (j < n && code.charAt(j) != '\n') {
                    char cj = code.charAt(j);
                    if (cj == '\\' && j + 1 < n) { j += 2; continue; }
                    if (cj == c) { j++; break; }
                    j++;
                }
                sb.setSpan(new ForegroundColorSpan(cString), i, j, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                i = j;
                continue;
            }
            // Identifier / keyword
            if (Character.isLetter(c) || c == '_') {
                int j = i + 1;
                while (j < n && (Character.isLetterOrDigit(code.charAt(j)) || code.charAt(j) == '_')) j++;
                String word = code.substring(i, j);
                if (CODE_KEYWORDS.contains(word)) {
                    sb.setSpan(new ForegroundColorSpan(cKeyword), i, j, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    sb.setSpan(new StyleSpan(Typeface.BOLD), i, j, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                }
                i = j;
                continue;
            }
            // Numeric literal
            if (Character.isDigit(c) && (i == 0 || !Character.isLetterOrDigit(code.charAt(i - 1)))) {
                int j = i + 1;
                while (j < n && (Character.isLetterOrDigit(code.charAt(j)) || code.charAt(j) == '.' || code.charAt(j) == '_')) j++;
                sb.setSpan(new ForegroundColorSpan(cNumber), i, j, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                i = j;
                continue;
            }
            i++;
        }
        return sb;
    }

    private static boolean isTableSep(String line) {
        String s = line.trim();
        if (!s.contains("|") || !s.contains("-")) return false;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c != '|' && c != '-' && c != ':' && c != ' ' && c != '\t') return false;
        }
        return true;
    }

    private static String[] splitTableRow(String line) {
        String s = line.trim();
        if (s.startsWith("|")) s = s.substring(1);
        if (s.endsWith("|")) s = s.substring(0, s.length() - 1);
        String[] raw = s.split("\\|", -1);
        for (int i = 0; i < raw.length; i++) raw[i] = raw[i].trim();
        return raw;
    }

    private static boolean isBulletLine(String ln) {
        String s = ln.replaceFirst("^\\s+", "");
        return s.length() >= 2 && (s.charAt(0) == '-' || s.charAt(0) == '*' || s.charAt(0) == '+') && s.charAt(1) == ' ';
    }

    private static boolean isOrderedLine(String ln) {
        String s = ln.trim();
        int i = 0;
        while (i < s.length() && Character.isDigit(s.charAt(i))) i++;
        return i > 0 && i + 1 < s.length() && s.charAt(i) == '.' && s.charAt(i + 1) == ' ';
    }

    /** Lightweight inline Markdown parser: `code`, **bold**, *italic*, ~~strike~~ */
    private CharSequence formatInline(String s) {
        SpannableStringBuilder sb = new SpannableStringBuilder();
        int n = s.length();
        int i = 0;
        while (i < n) {
            char c = s.charAt(i);
            // Inline code `...`
            if (c == '`') {
                int end = s.indexOf('`', i + 1);
                if (end > i + 1 && s.indexOf('\n', i + 1) == -1 || (end > i + 1 && end < s.indexOf('\n', i + 1))) {
                    int start = sb.length();
                    sb.append(' ').append(s.substring(i + 1, end)).append(' ');
                    int stop = sb.length();
                    sb.setSpan(new TypefaceSpan("monospace"), start, stop, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    sb.setSpan(new RelativeSizeSpan(0.88f), start, stop, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    sb.setSpan(new BackgroundColorSpan(pal.surfaceChip), start, stop, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    i = end + 1;
                    continue;
                }
            }
            // Bold **...**
            if (c == '*' && i + 1 < n && s.charAt(i + 1) == '*') {
                int end = s.indexOf("**", i + 2);
                if (end > i + 2) {
                    int start = sb.length();
                    sb.append(formatInline(s.substring(i + 2, end)));
                    sb.setSpan(new StyleSpan(Typeface.BOLD), start, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    i = end + 2;
                    continue;
                }
            }
            // Strikethrough ~~...~~
            if (c == '~' && i + 1 < n && s.charAt(i + 1) == '~') {
                int end = s.indexOf("~~", i + 2);
                if (end > i + 2) {
                    int start = sb.length();
                    sb.append(s.substring(i + 2, end));
                    sb.setSpan(new StrikethroughSpan(), start, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    i = end + 2;
                    continue;
                }
            }
            // Italic *...*
            if (c == '*' && (i + 1 < n && s.charAt(i + 1) != ' ' && s.charAt(i + 1) != '*')) {
                int end = s.indexOf('*', i + 1);
                if (end > i + 1 && s.charAt(end - 1) != ' ') {
                    int start = sb.length();
                    sb.append(s.substring(i + 1, end));
                    sb.setSpan(new StyleSpan(Typeface.ITALIC), start, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    i = end + 1;
                    continue;
                }
            }
            sb.append(c);
            i++;
        }
        return sb;
    }
}
