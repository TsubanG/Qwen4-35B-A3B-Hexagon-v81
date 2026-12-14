package com.qwen4.local;

import android.content.Context;
import android.os.Environment;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.UUID;

/**
 * Zero-dependency native JSON persistence for multi-conversation history,
 * System Prompt, 5-level thinking budget, sampling params, and theme mode.
 */
public final class ChatStore {
    public static final int[] BUDGET_VALUES    = {0, 256, 512, 1536, -1};
    public static final String[] BUDGET_NAMES  = {"关闭", "轻度", "标准", "深度", "无限"};
    public static final String[] BUDGET_EFFORTS = {"off", "low", "low", "high", "xhigh"};
    public static final String[] BUDGET_DESCS  = {
            "effort=off · 直接作答 · T=0.70 / P=0.80 / MinP=0.05 / K=20 / Pres=1.50 / DRY=0.80",
            "effort=low · 轻度思考 (256) · T=1.00 / P=0.95 / MinP=0.05 / K=20 / Pres=0.60 / DRY=0.80",
            "effort=low · 标准平衡 (512) · T=1.00 / P=0.95 / MinP=0.05 / K=20 / Pres=0.60 / DRY=0.80",
            "effort=high · 深入推导 (1536) · T=1.00 / P=0.95 / MinP=0.05 / K=20 / Pres=0.60 / DRY=0.80",
            "effort=xhigh · 完整自主思考 (-1) · T=1.00 / P=0.95 / MinP=0.05 / K=20 / Pres=0.60 / DRY=0.80"
    };

    // Stop / anomaly bitmask matching qwen4_host.c Q4_FLAG_*
    public static final int FLAG_THINK_FORCED      = 1;
    public static final int FLAG_THINK_LOOP_CLOSED = 2;
    public static final int FLAG_LOOP_ABORTED      = 4;
    public static final int FLAG_HIT_MAX_TOKENS    = 8;
    public static final int FLAG_HIT_CTX_LIMIT     = 16;
    public static final int FLAG_UNCLOSED_THINK    = 32;

    public static String effortForBudget(int budget) {
        if (budget == 0) return "off";
        if (budget > 0 && budget <= 512) return "low";
        if (budget > 512) return "high";
        return "xhigh";
    }

    public static String officialSystemHeader(int budget) {
        return "Reasoning effort is set to " + effortForBudget(budget) + ".";
    }

    public static int lowerBudgetStep(int curBudget) {
        if (curBudget < 0) return 1536;
        if (curBudget > 512) return 512;
        if (curBudget > 256) return 256;
        return 0;
    }

    public static final class Settings {
        public String systemPrompt = "";
        public int reasoningBudget = 512;
        public float temperature = 1.00f;
        public float topP = 0.95f;
        public int topK = 20;
        public float minP = 0.05f;
        public float presencePenalty = 0.60f;
        public float frequencyPenalty = 0.00f;
        public float repeatPenalty = 1.00f;
        public float dryMultiplier = 0.80f;
        public int maxTokens = 2048;
        public boolean customSampling = false;
        public int recipeVer = 4;
        public int themeMode = 0; // 0=Auto, 1=Light, 2=Dark

        public void resetDefaults() {
            systemPrompt = "";
            applyOfficialRecipe(reasoningBudget);
        }

        /**
         * Apply official Qwen4-35B-A3B sampling recipe for the given thinking depth
         * (with MinP=0.05 + DRY=0.80 + Thinking-ON Presence=0.60 to prevent tail drift & multi-line loops):
         * - Thinking OFF (off):             T=0.70, Top-P=0.80, Min-P=0.05, Top-K=20, Pres=1.50, Freq=0.00, Rep=1.00, DRY=0.80, Max=2048
         * - Thinking ON (low/high/xhigh):   T=1.00, Top-P=0.95, Min-P=0.05, Top-K=20, Pres=0.60, Freq=0.00, Rep=1.00, DRY=0.80, Max=2048..3584
         */
        public void applyOfficialRecipe(int newBudget) {
            this.reasoningBudget = newBudget;
            if (newBudget == 0) {
                this.temperature      = 0.70f;
                this.topP             = 0.80f;
                this.topK             = 20;
                this.minP             = 0.05f;
                this.presencePenalty  = 1.50f;
                this.frequencyPenalty = 0.00f;
                this.repeatPenalty    = 1.00f;
                this.dryMultiplier    = 0.80f;
                this.maxTokens        = 2048;
            } else {
                this.temperature      = 1.00f;
                this.topP             = 0.95f;
                this.topK             = 20;
                this.minP             = 0.05f;
                this.presencePenalty  = 0.60f;
                this.frequencyPenalty = 0.00f;
                this.repeatPenalty    = 1.00f;
                this.dryMultiplier    = 0.80f;
                if (newBudget < 0)        this.maxTokens = 3584;
                else if (newBudget > 512) this.maxTokens = 3072;
                else                      this.maxTokens = 2048;
            }
            this.customSampling = false;
            this.recipeVer = 4;
        }

        public void applyBudget(int newBudget) {
            applyOfficialRecipe(newBudget);
        }

        public String officialEffort() {
            return effortForBudget(reasoningBudget);
        }

        public String officialRecipeSummary() {
            return String.format(Locale.US, "effort=%s · T=%.2f · P=%.2f · MinP=%.2f · K=%d · Pres=%.2f · DRY=%.2f",
                    officialEffort(), temperature, topP, minP, topK, presencePenalty, dryMultiplier);
        }

        public String budgetShortLabel() {
            for (int i = 0; i < BUDGET_VALUES.length; i++) {
                if (BUDGET_VALUES[i] == reasoningBudget) return BUDGET_NAMES[i];
            }
            return String.valueOf(reasoningBudget);
        }
    }

    public static final class Message {
        public String id;
        public String role; // "user" or "assistant"
        public String content = "";
        public long ts;
        public boolean thinkUsed;
        public int budget;
        public int thinkToks;
        public double thinkSec;
        public boolean thinkForced;
        public int stopFlags;
        public boolean userStopped;
        public double tps;
        public double answerTps;
        public double answerSec;
        public int answerToks;
        public double prefillTps;
        public int predN;

        // Transient live prefill telemetry (not persisted)
        public transient boolean inPrefill;
        public transient int prefillDone;
        public transient int prefillTotal;
        public transient double prefillSec;
        public transient long prefillStartMs;

        public Message() {}

        public Message(String role, String content) {
            this.id = UUID.randomUUID().toString().substring(0, 8);
            this.role = role;
            this.content = content;
            this.ts = System.currentTimeMillis();
        }
    }

    public static final class Conversation {
        public String id;
        public String title = "新对话";
        public long createdAt;
        public long updatedAt;
        public final List<Message> messages = new ArrayList<>();

        public Conversation() {
            this.id = UUID.randomUUID().toString().substring(0, 10);
            long now = System.currentTimeMillis();
            this.createdAt = now;
            this.updatedAt = now;
        }
    }

    private final File storeFile;
    public final Settings settings = new Settings();
    public final List<Conversation> chats = new ArrayList<>();
    public String activeId;

    public ChatStore(Context ctx) {
        this.storeFile = new File(ctx.getFilesDir(), "qwen4_native_store_v1.json");
        load();
    }

    public Conversation active() {
        for (Conversation c : chats) {
            if (c.id.equals(activeId)) return c;
        }
        if (chats.isEmpty()) {
            Conversation c = new Conversation();
            chats.add(c);
            activeId = c.id;
        } else {
            activeId = chats.get(0).id;
        }
        return chats.get(0);
    }

    public Conversation newChat() {
        Conversation cur = active();
        if (cur.messages.isEmpty()) return cur;
        Conversation c = new Conversation();
        chats.add(0, c);
        activeId = c.id;
        save();
        return c;
    }

    public void deleteChat(String id) {
        chats.removeIf(c -> c.id.equals(id));
        if (chats.isEmpty()) {
            Conversation c = new Conversation();
            chats.add(c);
            activeId = c.id;
        } else if (id.equals(activeId)) {
            activeId = chats.get(0).id;
        }
        save();
    }

    public List<Conversation> sortedChats() {
        List<Conversation> out = new ArrayList<>(chats);
        Collections.sort(out, (a, b) -> Long.compare(b.updatedAt, a.updatedAt));
        return out;
    }

    public static String stripThink(String content, boolean thinkUsed) {
        String[] sp = splitThink(content, thinkUsed);
        return sp[3].trim();
    }

    /**
     * Strict state-machine parser for <think>...</think> blocks:
     * - Tracks EVERY <think> / </think> transition in order (handles re-opened <think>!).
     * - If thinking has NOT truly closed yet (even after exceeding preset budget!), ALL unclosed
     *   content stays strictly inside thinkText and done == "0" — NEVER leaks into answerText!
     * - Strips partial trailing "<think" / "</thin" tag prefixes during live streaming.
     * Returns [hasThink("1"/"0"), done("1"/"0"), thinkText, answerText].
     */
    public static String[] splitThink(String content, boolean thinkUsed) {
        if (content == null || content.isEmpty()) {
            return new String[]{thinkUsed ? "1" : "0", thinkUsed ? "0" : "1", "", ""};
        }
        String s = content;
        // Trim any incomplete trailing tag fragment while streaming ("<", "</", "</thi", etc.)
        int lastLt = s.lastIndexOf('<');
        if (lastLt >= 0 && lastLt >= s.length() - 8) {
            String tail = s.substring(lastLt);
            if ("<think>".startsWith(tail) || "</think>".startsWith(tail)) {
                s = s.substring(0, lastLt);
            }
        }

        boolean inThink = thinkUsed;
        boolean sawThink = thinkUsed;
        StringBuilder th = new StringBuilder();
        StringBuilder ans = new StringBuilder();

        int pos = 0;
        int n = s.length();
        while (pos < n) {
            if (inThink) {
                int closeIdx = s.indexOf("</think>", pos);
                if (closeIdx < 0) {
                    th.append(s, pos, n);
                    pos = n;
                } else {
                    if (th.length() > 0 && closeIdx > pos) th.append('\n');
                    th.append(s, pos, closeIdx);
                    inThink = false;
                    pos = closeIdx + 8;
                }
            } else {
                int openIdx = s.indexOf("<think>", pos);
                if (openIdx < 0) {
                    ans.append(s, pos, n);
                    pos = n;
                } else {
                    ans.append(s, pos, openIdx);
                    inThink = true;
                    sawThink = true;
                    pos = openIdx + 7;
                }
            }
        }

        String thStr = th.toString().replaceFirst("^\\n+", "");
        String ansStr = ans.toString().replaceFirst("^\\s+", "");
        if (!sawThink) {
            return new String[]{"0", "1", "", content};
        }
        return new String[]{"1", inThink ? "0" : "1", thStr, ansStr};
    }

    private static boolean isTrivialRepeatUnit(String s, int start, int len) {
        for (int i = 0; i < len; i++) {
            char ch = s.charAt(start + i);
            if (!Character.isWhitespace(ch)
                    && ch != '-' && ch != '=' && ch != '_' && ch != '*'
                    && ch != '#' && ch != '|' && ch != '.' && ch != '`') {
                return false;
            }
        }
        return true;
    }

    /** Fast tail repetition check for live streaming early-warning banner (low false positives, catches mutating loops). */
    public static boolean detectLiveLoopHint(String text) {
        if (text == null || text.length() < 25) return false;
        int len = text.length();
        int scan = Math.min(len, 1400);
        String tail = text.substring(len - scan);
        int tl = tail.length();
        int maxP = Math.min(450, tl / 3);
        for (int p = 1; p <= maxP; p++) {
            int maxM = Math.min(tl - p, 900);
            int m = 0;
            while (m < maxM && tail.charAt(tl - 1 - m) == tail.charAt(tl - 1 - m - p)) {
                m++;
            }
            boolean hit = (p == 1 && m >= 24)
                    || (p >= 2 && p <= 6 && m >= 28 && m >= p * 4)
                    || (p >= 7 && m >= p * 2 && m >= 24);
            if (hit && !isTrivialRepeatUnit(tail, tl - p, p)) {
                return true;
            }
        }
        if (tl >= 120) {
            int wStart = tl - Math.min(tl, 520);
            for (int off = 0; off <= 24; off += 12) {
                int nStart = tl - 24 - off;
                if (nStart < wStart) break;
                if (isTrivialRepeatUnit(tail, nStart, 24)) continue;
                String needle = tail.substring(nStart, nStart + 24);
                int hits = 0;
                int pos = wStart;
                while ((pos = tail.indexOf(needle, pos)) >= 0) {
                    hits++;
                    if (hits >= 4) return true;
                    pos += 24;
                }
            }
        }
        return false;
    }

    public File exportConversation(Context ctx, Conversation c, boolean asJson) throws Exception {
        String safe = (c.title == null ? "qwen4_chat" : c.title)
                .replaceAll("[^a-zA-Z0-9._\\-\\u4e00-\\u9fa5]", "_");
        if (safe.isEmpty()) safe = "qwen4_chat";
        if (safe.length() > 28) safe = safe.substring(0, 28);
        String ext = asJson ? ".json" : ".md";
        File dir = ctx.getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS);
        if (dir == null) dir = ctx.getFilesDir();
        if (!dir.exists()) dir.mkdirs();
        File out = new File(dir, safe + ext);

        String body;
        if (asJson) {
            JSONObject root = new JSONObject();
            root.put("exportedAt", new SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss", Locale.US).format(new Date()));
            root.put("model", "Qwen4-35B-A3B-Heretic-v3");
            root.put("conversation", serializeConv(c));
            body = root.toString(2);
        } else {
            StringBuilder md = new StringBuilder();
            md.append("# ").append(c.title).append("\n\n");
            if (settings.systemPrompt != null && !settings.systemPrompt.trim().isEmpty()) {
                md.append("> **System Prompt**: ").append(settings.systemPrompt.trim()).append("\n\n");
            }
            for (Message m : c.messages) {
                if ("user".equals(m.role)) {
                    md.append("## 用户\n\n").append(m.content).append("\n\n");
                } else {
                    md.append("## Qwen4\n\n");
                    String[] sp = splitThink(m.content, m.thinkUsed);
                    if ("1".equals(sp[0]) && !sp[2].isEmpty()) {
                        md.append("<details><summary>思考过程</summary>\n\n").append(sp[2]).append("\n\n</details>\n\n");
                    }
                    md.append(sp[3]).append("\n\n");
                }
            }
            body = md.toString();
        }
        try (FileOutputStream fos = new FileOutputStream(out)) {
            fos.write(body.getBytes(StandardCharsets.UTF_8));
        }
        return out;
    }

    public synchronized void load() {
        chats.clear();
        if (storeFile.exists()) {
            try {
                byte[] buf = new byte[(int) storeFile.length()];
                try (FileInputStream fis = new FileInputStream(storeFile)) {
                    int off = 0;
                    while (off < buf.length) {
                        int r = fis.read(buf, off, buf.length - off);
                        if (r <= 0) break;
                        off += r;
                    }
                }
                JSONObject root = new JSONObject(new String(buf, StandardCharsets.UTF_8));
                JSONObject s = root.optJSONObject("settings");
                if (s != null) {
                    settings.systemPrompt    = s.optString("systemPrompt", "");
                    settings.reasoningBudget = s.optInt("reasoningBudget", 512);
                    settings.themeMode       = s.optInt("themeMode", 0);
                    int rVer                 = s.optInt("recipeVer", 1);
                    boolean cust             = s.optBoolean("customSampling", false);
                    if (rVer < 2 || (rVer < 4 && !cust)) {
                        // Migrate legacy defaults cleanly to v4 Qwen4-35B-A3B recipe (MinP=0.05, DRY=0.80, Pres=0.60)!
                        settings.applyOfficialRecipe(settings.reasoningBudget);
                    } else {
                        settings.temperature      = (float) s.optDouble("temperature", 1.00);
                        settings.topP             = (float) s.optDouble("topP", 0.95);
                        settings.topK             = s.optInt("topK", 20);
                        settings.minP             = (float) s.optDouble("minP", 0.05);
                        settings.presencePenalty  = (float) s.optDouble("presencePenalty", settings.reasoningBudget == 0 ? 1.50 : 0.60);
                        settings.frequencyPenalty = (float) s.optDouble("frequencyPenalty", 0.00);
                        settings.repeatPenalty    = (float) s.optDouble("repeatPenalty", 1.00);
                        settings.dryMultiplier    = (float) s.optDouble("dryMultiplier", 0.80);
                        settings.maxTokens        = s.optInt("maxTokens", 2048);
                        settings.customSampling   = cust;
                        settings.recipeVer        = rVer;
                    }
                }
                activeId = root.optString("activeId", null);
                JSONArray arr = root.optJSONArray("chats");
                if (arr != null) {
                    for (int i = 0; i < arr.length(); i++) {
                        JSONObject co = arr.optJSONObject(i);
                        if (co == null) continue;
                        Conversation c = new Conversation();
                        c.id        = co.optString("id", c.id);
                        c.title     = co.optString("title", "新对话");
                        c.createdAt = co.optLong("createdAt", c.createdAt);
                        c.updatedAt = co.optLong("updatedAt", c.updatedAt);
                        JSONArray ma = co.optJSONArray("messages");
                        if (ma != null) {
                            for (int j = 0; j < ma.length(); j++) {
                                JSONObject mo = ma.optJSONObject(j);
                                if (mo == null) continue;
                                Message m = new Message();
                                m.id          = mo.optString("id", UUID.randomUUID().toString().substring(0, 8));
                                m.role        = mo.optString("role", "user");
                                m.content     = mo.optString("content", "");
                                m.ts          = mo.optLong("ts", 0);
                                m.thinkUsed   = mo.optBoolean("thinkUsed", false);
                                m.budget      = mo.optInt("budget", 0);
                                m.thinkToks   = mo.optInt("thinkToks", 0);
                                m.thinkSec    = mo.optDouble("thinkSec", 0.0);
                                m.thinkForced = mo.optBoolean("thinkForced", false);
                                m.stopFlags   = mo.optInt("stopFlags", m.thinkForced ? FLAG_THINK_FORCED : 0);
                                m.userStopped = mo.optBoolean("userStopped", false);
                                m.tps         = mo.optDouble("tps", 0.0);
                                m.answerTps   = mo.optDouble("answerTps", 0.0);
                                m.answerSec   = mo.optDouble("answerSec", 0.0);
                                m.answerToks  = mo.optInt("answerToks", 0);
                                m.prefillTps  = mo.optDouble("prefillTps", 0.0);
                                m.predN       = mo.optInt("predN", 0);
                                c.messages.add(m);
                            }
                        }
                        chats.add(c);
                    }
                }
            } catch (Throwable ignored) {}
        }
        if (chats.isEmpty()) {
            Conversation c = new Conversation();
            chats.add(c);
            activeId = c.id;
        }
        if (activeId == null) activeId = chats.get(0).id;
    }

    private JSONObject serializeConv(Conversation c) throws Exception {
        JSONObject co = new JSONObject();
        co.put("id", c.id);
        co.put("title", c.title);
        co.put("createdAt", c.createdAt);
        co.put("updatedAt", c.updatedAt);
        JSONArray ma = new JSONArray();
        for (Message m : c.messages) {
            JSONObject mo = new JSONObject();
            mo.put("id", m.id);
            mo.put("role", m.role);
            mo.put("content", m.content);
            mo.put("ts", m.ts);
            mo.put("thinkUsed", m.thinkUsed);
            mo.put("budget", m.budget);
            mo.put("thinkToks", m.thinkToks);
            mo.put("thinkSec", m.thinkSec);
            mo.put("thinkForced", m.thinkForced);
            mo.put("stopFlags", m.stopFlags);
            mo.put("userStopped", m.userStopped);
            mo.put("tps", m.tps);
            mo.put("answerTps", m.answerTps);
            mo.put("answerSec", m.answerSec);
            mo.put("answerToks", m.answerToks);
            mo.put("prefillTps", m.prefillTps);
            mo.put("predN", m.predN);
            ma.put(mo);
        }
        co.put("messages", ma);
        return co;
    }

    public synchronized void save() {
        try {
            JSONObject root = new JSONObject();
            JSONObject s = new JSONObject();
            s.put("systemPrompt", settings.systemPrompt);
            s.put("reasoningBudget", settings.reasoningBudget);
            s.put("temperature", settings.temperature);
            s.put("topP", settings.topP);
            s.put("topK", settings.topK);
            s.put("minP", settings.minP);
            s.put("presencePenalty", settings.presencePenalty);
            s.put("frequencyPenalty", settings.frequencyPenalty);
            s.put("repeatPenalty", settings.repeatPenalty);
            s.put("dryMultiplier", settings.dryMultiplier);
            s.put("maxTokens", settings.maxTokens);
            s.put("customSampling", settings.customSampling);
            s.put("recipeVer", settings.recipeVer);
            s.put("themeMode", settings.themeMode);
            root.put("settings", s);
            root.put("activeId", activeId);
            JSONArray ca = new JSONArray();
            for (Conversation c : chats) ca.put(serializeConv(c));
            root.put("chats", ca);

            File tmp = new File(storeFile.getParentFile(), storeFile.getName() + ".tmp");
            try (FileOutputStream fos = new FileOutputStream(tmp)) {
                fos.write(root.toString().getBytes(StandardCharsets.UTF_8));
            }
            if (!tmp.renameTo(storeFile)) {
                try (FileOutputStream fos = new FileOutputStream(storeFile)) {
                    fos.write(root.toString().getBytes(StandardCharsets.UTF_8));
                }
                tmp.delete();
            }
        } catch (Throwable ignored) {}
    }

    public static String formatRelativeTime(long ts) {
        long diffSec = Math.max(0, (System.currentTimeMillis() - ts) / 1000L);
        if (diffSec < 60) return "刚刚";
        Date d = new Date(ts);
        Date now = new Date();
        SimpleDateFormat dayFmt = new SimpleDateFormat("yyyyMMdd", Locale.US);
        if (dayFmt.format(d).equals(dayFmt.format(now))) {
            return new SimpleDateFormat("HH:mm", Locale.US).format(d);
        }
        return new SimpleDateFormat("MM-dd HH:mm", Locale.US).format(d);
    }
}
