package com.qwen4.local;

import android.content.Context;
import android.content.res.Configuration;

public final class ThemePalette {
    public final boolean dark;
    public final int bg;
    public final int bgElevated;
    public final int surfacePill;
    public final int surfaceChip;
    public final int surfaceCode;
    public final int codeHeader;
    public final int divider;
    public final int textPrimary;
    public final int textSecondary;
    public final int textMuted;
    public final int accentBg;
    public final int accentFg;
    public final int statusReady;
    public final int statusLoading;
    public final int statusIdle;
    public final int danger;
    public final int dangerSoft;
    public final int thinkLine;

    private ThemePalette(boolean dark) {
        this.dark = dark;
        if (dark) {
            bg            = 0xFF000000;
            bgElevated    = 0xFF141416;
            surfacePill   = 0xFF1E1E22;
            surfaceChip   = 0xFF28282D;
            surfaceCode   = 0xFF121215;
            codeHeader    = 0xFF1B1B1F;
            divider       = 0xFF242429;
            textPrimary   = 0xFFF5F5F7;
            textSecondary = 0xFF9E9EA8;
            textMuted     = 0xFF6E6E78;
            accentBg      = 0xFFF5F5F7;
            accentFg      = 0xFF000000;
            statusReady   = 0xFF22C55E;
            statusLoading = 0xFFF59E0B;
            statusIdle    = 0xFF71717A;
            danger        = 0xFFEF4444;
            dangerSoft    = 0x26EF4444;
            thinkLine     = 0xFF383840;
        } else {
            bg            = 0xFFFFFFFF;
            bgElevated    = 0xFFF7F7F8;
            surfacePill   = 0xFFF3F3F5;
            surfaceChip   = 0xFFECECEF;
            surfaceCode   = 0xFFF6F6F8;
            codeHeader    = 0xFFECECEF;
            divider       = 0xFFE6E6EA;
            textPrimary   = 0xFF0D0D0D;
            textSecondary = 0xFF63636C;
            textMuted     = 0xFF94949E;
            accentBg      = 0xFF0D0D0D;
            accentFg      = 0xFFFFFFFF;
            statusReady   = 0xFF10A37F;
            statusLoading = 0xFFD97706;
            statusIdle    = 0xFFA1A1AA;
            danger        = 0xFFDC2626;
            dangerSoft    = 0x1ADC2626;
            thinkLine     = 0xFFD4D4DC;
        }
    }

    // themeMode: 0 = Follow System, 1 = Light, 2 = Dark
    public static ThemePalette resolve(Context ctx, int themeMode) {
        if (themeMode == 1) return new ThemePalette(false);
        if (themeMode == 2) return new ThemePalette(true);
        int uiMode = ctx.getResources().getConfiguration().uiMode & Configuration.UI_MODE_NIGHT_MASK;
        return new ThemePalette(uiMode == Configuration.UI_MODE_NIGHT_YES);
    }
}
