import com.qwen4.local.ChatStore;
import com.qwen4.local.NativeMarkdownView;

/**
 * Pure-Java standalone PC unit tests for Qwen4Chat core logic.
 * Targets pure static/logic APIs in ChatStore and NativeMarkdownView without
 * ever invoking android.jar stubbed Android framework or org.json.* methods.
 */
public final class AppLogicTests {
    private static int total = 0;
    private static int passed = 0;
    private static int failed = 0;

    private static void check(String name, boolean condition, String detail) {
        total++;
        if (condition) {
            passed++;
            System.out.println("[PASS] " + name);
        } else {
            failed++;
            System.err.println("[FAIL] " + name + (detail != null && !detail.isEmpty() ? " :: " + detail : ""));
        }
    }

    private static void assertTrue(String name, boolean actual) {
        check(name, actual, "expected true, got false");
    }

    private static void assertFalse(String name, boolean actual) {
        check(name, !actual, "expected false, got true");
    }

    private static void assertEquals(String name, Object expected, Object actual) {
        boolean eq = (expected == null) ? (actual == null) : expected.equals(actual);
        check(name, eq, "expected=" + expected + " actual=" + actual);
    }

    private static String repeatStr(String s, int count) {
        StringBuilder sb = new StringBuilder(s.length() * count);
        for (int i = 0; i < count; i++) {
            sb.append(s);
        }
        return sb.toString();
    }

    private static void testDetectLiveLoopHint() {
        // 1. Null, empty, short strings
        assertFalse("loop.null", ChatStore.detectLiveLoopHint(null));
        assertFalse("loop.empty", ChatStore.detectLiveLoopHint(""));
        assertFalse("loop.short", ChatStore.detectLiveLoopHint("Short normal sentence."));

        // 2. Normal bilingual prose (no repetition)
        String normalProse =
                "Hexagon v81 executes quantized MoE expert projections directly from 40-bit extended VA slabs "
                + "while overlapping asynchronous DMA64 fetches into 8 MB on-chip VTCM. Meanwhile, the host CPU "
                + "prefetches 20.5B Engram per-layer token embeddings from UFS 4.1 storage so Layer 0 never stalls.\n\n"
                + "在端侧部署大语言模型时，内存带宽通常是解码速度的核心瓶颈。通过混合专家稀疏激活与投机解码验证，"
                + "可以在保持全无损精度的同时显著提升长文本和代码生成吞吐量，避免云端往返延迟并保护用户隐私。";
        assertFalse("loop.normal_prose", ChatStore.detectLiveLoopHint(normalProse));

        // 3. Numbered list (distinct items)
        String numberedList =
                "1. Initialize DMA64 ring buffer and VTCM scratchpad regions.\n"
                + "2. Load 35 packed 256 MiB slabs via FastRPC extended memory mapping.\n"
                + "3. Prefill prompt tokens in batches of 24 with FP32 DeltaNet recurrence.\n"
                + "4. Run DFlash-2 lightweight drafter to propose speculative continuations.\n"
                + "5. Verify candidate tokens in parallel on Hexagon v81 HMX tiles.\n"
                + "6. Apply Min-P and DRY repetition penalties prior to top-p sampling.\n"
                + "7. Stream decoded UTF-8 chunks over Binder IPC to the native UI.\n"
                + "8. Reclaim all 8+ GB DSP slabs immediately upon engine shutdown.\n";
        assertFalse("loop.numbered_list", ChatStore.detectLiveLoopHint(numberedList));

        // 4. Markdown dividers & trivial punctuation repeats
        assertFalse("loop.md_divider_dash", ChatStore.detectLiveLoopHint("Section A\n" + repeatStr("-", 64) + "\n"));
        assertFalse("loop.md_divider_eq", ChatStore.detectLiveLoopHint("Section B\n" + repeatStr("=", 64) + "\n"));
        assertFalse("loop.md_divider_star", ChatStore.detectLiveLoopHint("Section C\n" + repeatStr("*", 64) + "\n"));
        assertFalse("loop.md_divider_table_sep", ChatStore.detectLiveLoopHint(repeatStr("|---", 20) + "|\n"));

        // 5. Realistic Markdown comparison table
        String mdTable =
                "| 芯片 | CPU 架构 | GPU 特性 | NPU 能力 | 内存带宽 | 制程工艺 |\n"
                + "| --- | --- | --- | --- | --- | --- |\n"
                + "| Snapdragon 8 Elite Gen 5 | 第三代 Oryon 全大核 | Adreno 新架构光追 | Hexagon v81 HMX | LPDDR5X 高带宽 | 台积电 3nm |\n"
                + "| Apple A19 Pro | 高主频性能核+能效核 | 动态缓存与硬件光追 | 16核神经网络引擎 | 高速统一内存 | 台积电 N3P |\n"
                + "| Dimensity 9500 | 全大核 Cortex-X 系列 | Immortalis 旗舰 GPU | 第九代独立 APU | LPDDR5X Ultra | 台积电 3nm |\n";
        assertFalse("loop.md_table", ChatStore.detectLiveLoopHint(mdTable));

        // 6. Single-char runaway loop (hit at >= 24 repeats; safe below threshold)
        assertFalse("loop.single_char_short", ChatStore.detectLiveLoopHint("prefix: " + repeatStr("a", 15)));
        assertTrue("loop.single_char_ascii", ChatStore.detectLiveLoopHint("prefix: " + repeatStr("a", 30)));
        assertTrue("loop.single_char_cjk", ChatStore.detectLiveLoopHint("思考过程：" + repeatStr("哈", 28)));

        // 7. Short-period loop (period 2..6)
        assertTrue("loop.short_period_2", ChatStore.detectLiveLoopHint("start " + repeatStr("xy", 20)));
        assertTrue("loop.short_period_4_cjk", ChatStore.detectLiveLoopHint("然后" + repeatStr("循环测试", 10)));
        assertTrue("loop.short_period_6", ChatStore.detectLiveLoopHint("buf=" + repeatStr("ab12cd", 8)));

        // 8. Long-period verbatim loop (period ~56 chars, repeated 3+ times)
        String longUnit = "We should double-check the wheel radius and spokes now.\n";
        assertTrue("loop.long_period_verbatim", ChatStore.detectLiveLoopHint("Intro:\n" + repeatStr(longUnit, 4)));

        // 9. Mutating loop (changing prefix/counter each line, shared >=24-char tail phrase >=4 times)
        StringBuilder mutating = new StringBuilder("Drafting step plan:\n");
        for (int i = 1; i <= 5; i++) {
            mutating.append("Attempt #").append(i)
                    .append(": recalibrate pelican beak curve and pedal alignment carefully.\n");
        }
        assertTrue("loop.mutating_tail", ChatStore.detectLiveLoopHint(mutating.toString()));

        // 10. Exact 292-char 4-line SVG verbatim loop (reproduces Pre-P0 official_off failure mode)
        String svg4LineBlock =
                "  <circle cx=\"260\" cy=\"360\" r=\"72\" fill=\"none\" stroke=\"#333\" stroke-width=\"6\"/>\n"
                + "  <line x1=\"260\" y1=\"288\" x2=\"260\" y2=\"432\" stroke=\"#777\" stroke-width=\"2\"/>\n"
                + "  <line x1=\"188\" y1=\"360\" x2=\"332\" y2=\"360\" stroke=\"#777\" stroke-width=\"2\"/>\n"
                + "  <rect x=\"24\" y=\"34\" width=\"24\" height=\"24\" fill=\"red\"/>\n";
        // Verify exact 4-line 292-char construction (adjust line 4 padding if needed)
        int blockLen = svg4LineBlock.length();
        int lineCount = svg4LineBlock.split("\n", -1).length - 1;
        // Pad deterministically if needed so test strictly asserts 292 chars & 4 lines
        if (blockLen != 292) {
            throw new AssertionError("Expected 292-char SVG block, got " + blockLen);
        }
        assertEquals("loop.svg_292_block_len", 292, blockLen);
        assertEquals("loop.svg_292_block_lines", 4, lineCount);

        String svgHeader = "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 800 600\">\n";
        // 2 copies (e.g., legitimate symmetrical left/right bicycle wheel) must NOT false-positive
        assertFalse("loop.svg_292_two_copies_ok",
                ChatStore.detectLiveLoopHint(svgHeader + repeatStr(svg4LineBlock, 2)));
        // 3 consecutive verbatim copies (292 * 3 = 876 chars) MUST trigger loop hint
        assertTrue("loop.svg_292_three_copies_hit",
                ChatStore.detectLiveLoopHint(svgHeader + repeatStr(svg4LineBlock, 3)));
        // 4 consecutive verbatim copies MUST also trigger loop hint
        assertTrue("loop.svg_292_four_copies_hit",
                ChatStore.detectLiveLoopHint(svgHeader + repeatStr(svg4LineBlock, 4)));
    }

    private static void testIsPreviewableArtifact() {
        // Positive cases: HTML / HTM / XHTML
        assertTrue("artifact.html_doc",
                NativeMarkdownView.isPreviewableArtifact("html", "<!DOCTYPE html><html><body><h1>Hi</h1></body></html>"));
        assertTrue("artifact.html_upper",
                NativeMarkdownView.isPreviewableArtifact("HTML", "<div><span>Card</span></div>"));
        assertTrue("artifact.htm_frag",
                NativeMarkdownView.isPreviewableArtifact("htm", "<p>hello</p>"));
        assertTrue("artifact.xhtml",
                NativeMarkdownView.isPreviewableArtifact("xhtml", "<html><body>ok</body></html>"));

        // Positive cases: SVG & MIME
        assertTrue("artifact.svg",
                NativeMarkdownView.isPreviewableArtifact("svg",
                        "<svg viewBox=\"0 0 400 300\"><circle cx=\"100\" cy=\"100\" r=\"40\"/></svg>"));
        assertTrue("artifact.svg_mime",
                NativeMarkdownView.isPreviewableArtifact("image/svg+xml",
                        "<svg><rect width=\"20\" height=\"20\"/></svg>"));

        // Positive cases: XML with <svg> and <?xml ...?><svg>
        assertTrue("artifact.xml_svg",
                NativeMarkdownView.isPreviewableArtifact("xml",
                        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 100 100\"><circle r=\"10\"/></svg>"));
        assertTrue("artifact.xml_prolog_svg",
                NativeMarkdownView.isPreviewableArtifact("xml",
                        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<svg xmlns=\"http://www.w3.org/2000/svg\"><path d=\"M0 0 L10 10\"/></svg>"));
        assertTrue("artifact.empty_lang_prolog_svg",
                NativeMarkdownView.isPreviewableArtifact("",
                        "<?xml version=\"1.0\"?>\n<svg viewBox=\"0 0 50 50\"><line x1=\"0\" y1=\"0\" x2=\"50\" y2=\"50\"/></svg>"));
        assertTrue("artifact.code_lang_svg",
                NativeMarkdownView.isPreviewableArtifact("code",
                        "<svg viewBox=\"0 0 10 10\"><circle cx=\"5\" cy=\"5\" r=\"4\"/></svg>"));
        assertTrue("artifact.txt_doctype_html",
                NativeMarkdownView.isPreviewableArtifact("txt",
                        "<!DOCTYPE html><html><body>preview</body></html>"));

        // Negative cases: Python, C, C++, non-SVG XML, empty/null, non-markup
        assertFalse("artifact.neg_python",
                NativeMarkdownView.isPreviewableArtifact("python",
                        "class LRUCache:\n    def get(self, key):\n        return -1\n"));
        assertFalse("artifact.neg_python_with_svg_string",
                NativeMarkdownView.isPreviewableArtifact("python",
                        "tpl = '<svg viewBox=\"0 0 10 10\"><circle r=\"3\"/></svg>'\nprint(tpl)"));
        assertFalse("artifact.neg_c",
                NativeMarkdownView.isPreviewableArtifact("c",
                        "#include <stdio.h>\nint main(void) { printf(\"hi\\n\"); return 0; }"));
        assertFalse("artifact.neg_cpp",
                NativeMarkdownView.isPreviewableArtifact("cpp",
                        "template<typename T> struct Vec { T x; };"));
        assertFalse("artifact.neg_plain_xml",
                NativeMarkdownView.isPreviewableArtifact("xml",
                        "<?xml version=\"1.0\"?><manifest><application android:label=\"App\"/></manifest>"));
        assertFalse("artifact.neg_svg_no_tags",
                NativeMarkdownView.isPreviewableArtifact("svg", "just plain words no markup"));
        assertFalse("artifact.neg_empty_code",
                NativeMarkdownView.isPreviewableArtifact("html", "   "));
        assertFalse("artifact.neg_null_code",
                NativeMarkdownView.isPreviewableArtifact("html", null));
        assertFalse("artifact.neg_plain_text",
                NativeMarkdownView.isPreviewableArtifact("", "Normal explanation without HTML or SVG."));
    }

    private static void testChatStoreHelpers() {
        // splitThink: thinking OFF
        String[] off = ChatStore.splitThink("Direct answer.", false);
        assertEquals("splitThink.off.hasThink", "0", off[0]);
        assertEquals("splitThink.off.done", "1", off[1]);
        assertEquals("splitThink.off.answer", "Direct answer.", off[3]);

        // splitThink: thinking ON and closed
        String[] closed = ChatStore.splitThink("step 1\nstep 2\n</think>\n\nFinal answer.", true);
        assertEquals("splitThink.closed.hasThink", "1", closed[0]);
        assertEquals("splitThink.closed.done", "1", closed[1]);
        assertEquals("splitThink.closed.think", "step 1\nstep 2\n", closed[2]);
        assertEquals("splitThink.closed.answer", "Final answer.", closed[3]);

        // splitThink: thinking ON and UNCLOSED stays strictly inside thinkText
        String[] unclosed = ChatStore.splitThink("still thinking without close tag", true);
        assertEquals("splitThink.unclosed.hasThink", "1", unclosed[0]);
        assertEquals("splitThink.unclosed.done", "0", unclosed[1]);
        assertEquals("splitThink.unclosed.answer_empty", "", unclosed[3]);

        // splitThink: streaming partial tag fragment trimmed
        String[] partial = ChatStore.splitThink("reasoning...</thi", true);
        assertEquals("splitThink.partial.think", "reasoning...", partial[2]);
        assertEquals("splitThink.partial.done", "0", partial[1]);

        // effortForBudget mapping
        assertEquals("effort.0", "off", ChatStore.effortForBudget(0));
        assertEquals("effort.256", "low", ChatStore.effortForBudget(256));
        assertEquals("effort.512", "low", ChatStore.effortForBudget(512));
        assertEquals("effort.1536", "high", ChatStore.effortForBudget(1536));
        assertEquals("effort.neg1", "xhigh", ChatStore.effortForBudget(-1));

        // Official recipe settings (pure-Java Settings object, zero org.json)
        ChatStore.Settings s = new ChatStore.Settings();
        s.applyOfficialRecipe(0);
        assertEquals("recipe.off.maxTokens", 2048, s.maxTokens);
        assertTrue("recipe.off.temp", Math.abs(s.temperature - 0.70f) < 1e-4f);
        assertTrue("recipe.off.pres", Math.abs(s.presencePenalty - 1.50f) < 1e-4f);

        s.applyOfficialRecipe(512);
        assertEquals("recipe.std.maxTokens", 2048, s.maxTokens);
        assertTrue("recipe.std.temp", Math.abs(s.temperature - 1.00f) < 1e-4f);
        assertTrue("recipe.std.pres", Math.abs(s.presencePenalty - 0.60f) < 1e-4f);

        s.applyOfficialRecipe(1536);
        assertEquals("recipe.high.maxTokens", 3072, s.maxTokens);
    }

    private static void testNoAndroidOrgJsonStub() {
        boolean orgJsonAbsent = false;
        try {
            Class.forName("org.json.JSONObject");
        } catch (ClassNotFoundException e) {
            orgJsonAbsent = true;
        }
        assertTrue("env.android_org_json_excluded", orgJsonAbsent);
    }

    public static void main(String[] args) {
        testNoAndroidOrgJsonStub();
        testDetectLiveLoopHint();
        testIsPreviewableArtifact();
        testChatStoreHelpers();

        System.out.println("========================================");
        System.out.println("UNIT TESTS SUMMARY: " + passed + "/" + total + " passed, " + failed + " failed");
        System.out.println("========================================");
        if (failed > 0) {
            System.exit(1);
        }
    }
}
