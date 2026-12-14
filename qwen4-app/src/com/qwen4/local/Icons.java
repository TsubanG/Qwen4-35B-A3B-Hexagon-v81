package com.qwen4.local;

import android.graphics.Canvas;
import android.graphics.ColorFilter;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.PixelFormat;
import android.graphics.Rect;
import android.graphics.RectF;
import android.graphics.drawable.Drawable;

/**
 * Crisp resolution-independent minimalist vector drawables rendered directly via Canvas.
 * Zero external icon fonts, zero bitmaps, razor-sharp on high-DPI OLED displays.
 */
public final class Icons {
    public enum Kind {
        MENU, NEW_CHAT, SLIDERS, ARROW_UP, STOP, SPARK,
        CHEVRON_DOWN, CHEVRON_RIGHT, COPY, CHECK, REFRESH, EDIT,
        TRASH, DOWNLOAD, CLOSE, CPU, LOCK, BOLT, SUN_MOON, PLAY
    }

    public static Drawable of(Kind kind, int color, int sizePx) {
        return new VectorIcon(kind, color, sizePx);
    }

    private static final class VectorIcon extends Drawable {
        private final Kind kind;
        private final int sizePx;
        private final Paint stroke;
        private final Paint fill;

        VectorIcon(Kind kind, int color, int sizePx) {
            this.kind = kind;
            this.sizePx = sizePx;
            this.stroke = new Paint(Paint.ANTI_ALIAS_FLAG);
            this.stroke.setColor(color);
            this.stroke.setStyle(Paint.Style.STROKE);
            this.stroke.setStrokeCap(Paint.Cap.ROUND);
            this.stroke.setStrokeJoin(Paint.Join.ROUND);

            this.fill = new Paint(Paint.ANTI_ALIAS_FLAG);
            this.fill.setColor(color);
            this.fill.setStyle(Paint.Style.FILL);
        }

        @Override
        public int getIntrinsicWidth() { return sizePx; }

        @Override
        public int getIntrinsicHeight() { return sizePx; }

        @Override
        public void draw(Canvas c) {
            Rect b = getBounds();
            float w = b.width() > 0 ? b.width() : sizePx;
            float h = b.height() > 0 ? b.height() : sizePx;
            float s = Math.min(w, h);
            float ox = b.left + (w - s) * 0.5f;
            float oy = b.top + (h - s) * 0.5f;
            float u = s / 24f;
            stroke.setStrokeWidth(Math.max(1.5f, 1.85f * u));

            c.save();
            c.translate(ox, oy);
            switch (kind) {
                case MENU:
                    c.drawLine(3.5f * u, 8f * u, 20.5f * u, 8f * u, stroke);
                    c.drawLine(3.5f * u, 16f * u, 15.5f * u, 16f * u, stroke);
                    break;
                case NEW_CHAT: {
                    Path box = new Path();
                    box.moveTo(11f * u, 4.5f * u);
                    box.lineTo(6.5f * u, 4.5f * u);
                    box.quadTo(4.5f * u, 4.5f * u, 4.5f * u, 6.5f * u);
                    box.lineTo(4.5f * u, 17.5f * u);
                    box.quadTo(4.5f * u, 19.5f * u, 6.5f * u, 19.5f * u);
                    box.lineTo(17.5f * u, 19.5f * u);
                    box.quadTo(19.5f * u, 19.5f * u, 19.5f * u, 17.5f * u);
                    box.lineTo(19.5f * u, 13f * u);
                    c.drawPath(box, stroke);
                    Path pen = new Path();
                    pen.moveTo(18.2f * u, 3.8f * u);
                    pen.lineTo(20.2f * u, 5.8f * u);
                    pen.lineTo(12.2f * u, 13.8f * u);
                    pen.lineTo(9.6f * u, 14.4f * u);
                    pen.lineTo(10.2f * u, 11.8f * u);
                    pen.close();
                    c.drawPath(pen, stroke);
                    break;
                }
                case SLIDERS:
                    c.drawLine(4f * u, 8f * u, 20f * u, 8f * u, stroke);
                    c.drawLine(4f * u, 16f * u, 20f * u, 16f * u, stroke);
                    c.drawCircle(9.5f * u, 8f * u, 2.3f * u, fill);
                    c.drawCircle(15.5f * u, 16f * u, 2.3f * u, fill);
                    break;
                case ARROW_UP:
                    stroke.setStrokeWidth(Math.max(2f, 2.3f * u));
                    c.drawLine(12f * u, 18.5f * u, 12f * u, 5.8f * u, stroke);
                    c.drawLine(6.8f * u, 10.8f * u, 12f * u, 5.5f * u, stroke);
                    c.drawLine(17.2f * u, 10.8f * u, 12f * u, 5.5f * u, stroke);
                    break;
                case STOP:
                    c.drawRoundRect(new RectF(7f * u, 7f * u, 17f * u, 17f * u), 2.5f * u, 2.5f * u, fill);
                    break;
                case SPARK: {
                    Path p = new Path();
                    p.moveTo(12f * u, 3.2f * u);
                    p.quadTo(12.6f * u, 11.4f * u, 20.8f * u, 12f * u);
                    p.quadTo(12.6f * u, 12.6f * u, 12f * u, 20.8f * u);
                    p.quadTo(11.4f * u, 12.6f * u, 3.2f * u, 12f * u);
                    p.quadTo(11.4f * u, 11.4f * u, 12f * u, 3.2f * u);
                    p.close();
                    c.drawPath(p, stroke);
                    break;
                }
                case CHEVRON_DOWN:
                    c.drawLine(6.5f * u, 9.5f * u, 12f * u, 15f * u, stroke);
                    c.drawLine(17.5f * u, 9.5f * u, 12f * u, 15f * u, stroke);
                    break;
                case CHEVRON_RIGHT:
                    c.drawLine(9.5f * u, 6.5f * u, 15f * u, 12f * u, stroke);
                    c.drawLine(9.5f * u, 17.5f * u, 15f * u, 12f * u, stroke);
                    break;
                case COPY:
                    c.drawRoundRect(new RectF(9f * u, 9f * u, 19.5f * u, 19.5f * u), 2f * u, 2f * u, stroke);
                    Path back = new Path();
                    back.moveTo(6.5f * u, 15f * u);
                    back.lineTo(5.5f * u, 15f * u);
                    back.quadTo(4.5f * u, 15f * u, 4.5f * u, 13.5f * u);
                    back.lineTo(4.5f * u, 6f * u);
                    back.quadTo(4.5f * u, 4.5f * u, 6f * u, 4.5f * u);
                    back.lineTo(13.5f * u, 4.5f * u);
                    back.quadTo(15f * u, 4.5f * u, 15f * u, 6f * u);
                    back.lineTo(15f * u, 6.5f * u);
                    c.drawPath(back, stroke);
                    break;
                case CHECK:
                    stroke.setStrokeWidth(Math.max(2f, 2.2f * u));
                    c.drawLine(5.5f * u, 12.5f * u, 10f * u, 17f * u, stroke);
                    c.drawLine(10f * u, 17f * u, 19f * u, 7.5f * u, stroke);
                    break;
                case REFRESH: {
                    RectF arc = new RectF(5f * u, 5f * u, 19f * u, 19f * u);
                    c.drawArc(arc, -40f, 290f, false, stroke);
                    c.drawLine(18.2f * u, 4.5f * u, 18.8f * u, 9.2f * u, stroke);
                    c.drawLine(14.2f * u, 8.6f * u, 18.8f * u, 9.2f * u, stroke);
                    break;
                }
                case EDIT: {
                    Path ep = new Path();
                    ep.moveTo(16.5f * u, 4.5f * u);
                    ep.lineTo(19.5f * u, 7.5f * u);
                    ep.lineTo(8.5f * u, 18.5f * u);
                    ep.lineTo(4.5f * u, 19.5f * u);
                    ep.lineTo(5.5f * u, 15.5f * u);
                    ep.close();
                    c.drawPath(ep, stroke);
                    break;
                }
                case TRASH:
                    c.drawLine(4.5f * u, 7f * u, 19.5f * u, 7f * u, stroke);
                    c.drawLine(9.5f * u, 4.5f * u, 14.5f * u, 4.5f * u, stroke);
                    c.drawRoundRect(new RectF(6.5f * u, 7f * u, 17.5f * u, 19.5f * u), 2f * u, 2f * u, stroke);
                    c.drawLine(10f * u, 10.5f * u, 10f * u, 16f * u, stroke);
                    c.drawLine(14f * u, 10.5f * u, 14f * u, 16f * u, stroke);
                    break;
                case DOWNLOAD:
                    c.drawLine(12f * u, 4.5f * u, 12f * u, 15f * u, stroke);
                    c.drawLine(8f * u, 11.2f * u, 12f * u, 15.2f * u, stroke);
                    c.drawLine(16f * u, 11.2f * u, 12f * u, 15.2f * u, stroke);
                    c.drawLine(5f * u, 19f * u, 19f * u, 19f * u, stroke);
                    break;
                case CLOSE:
                    c.drawLine(6.5f * u, 6.5f * u, 17.5f * u, 17.5f * u, stroke);
                    c.drawLine(17.5f * u, 6.5f * u, 6.5f * u, 17.5f * u, stroke);
                    break;
                case CPU:
                    c.drawRoundRect(new RectF(6.5f * u, 6.5f * u, 17.5f * u, 17.5f * u), 2.5f * u, 2.5f * u, stroke);
                    c.drawRoundRect(new RectF(9.5f * u, 9.5f * u, 14.5f * u, 14.5f * u), 1f * u, 1f * u, stroke);
                    c.drawLine(9.5f * u, 3.5f * u, 9.5f * u, 6.5f * u, stroke);
                    c.drawLine(14.5f * u, 3.5f * u, 14.5f * u, 6.5f * u, stroke);
                    c.drawLine(9.5f * u, 17.5f * u, 9.5f * u, 20.5f * u, stroke);
                    c.drawLine(14.5f * u, 17.5f * u, 14.5f * u, 20.5f * u, stroke);
                    c.drawLine(3.5f * u, 9.5f * u, 6.5f * u, 9.5f * u, stroke);
                    c.drawLine(3.5f * u, 14.5f * u, 6.5f * u, 14.5f * u, stroke);
                    c.drawLine(17.5f * u, 9.5f * u, 20.5f * u, 9.5f * u, stroke);
                    c.drawLine(17.5f * u, 14.5f * u, 20.5f * u, 14.5f * u, stroke);
                    break;
                case LOCK:
                    c.drawRoundRect(new RectF(5.5f * u, 11f * u, 18.5f * u, 19.5f * u), 2.5f * u, 2.5f * u, stroke);
                    c.drawArc(new RectF(8f * u, 4.5f * u, 16f * u, 14.5f * u), 180f, 180f, false, stroke);
                    c.drawLine(8f * u, 9.5f * u, 8f * u, 11f * u, stroke);
                    c.drawLine(16f * u, 9.5f * u, 16f * u, 11f * u, stroke);
                    break;
                case BOLT: {
                    Path bp = new Path();
                    bp.moveTo(13.2f * u, 3.5f * u);
                    bp.lineTo(6f * u, 13.2f * u);
                    bp.lineTo(11.6f * u, 13.2f * u);
                    bp.lineTo(10.8f * u, 20.5f * u);
                    bp.lineTo(18f * u, 10.8f * u);
                    bp.lineTo(12.4f * u, 10.8f * u);
                    bp.close();
                    c.drawPath(bp, stroke);
                    break;
                }
                case SUN_MOON:
                    c.drawCircle(12f * u, 12f * u, 6.5f * u, stroke);
                    c.drawArc(new RectF(5.5f * u, 5.5f * u, 18.5f * u, 18.5f * u), -90f, 180f, true, fill);
                    break;
                case PLAY: {
                    Path pp = new Path();
                    pp.moveTo(8f * u, 5.5f * u);
                    pp.lineTo(19f * u, 12f * u);
                    pp.lineTo(8f * u, 18.5f * u);
                    pp.close();
                    c.drawPath(pp, fill);
                    break;
                }
            }
            c.restore();
        }

        @Override public void setAlpha(int alpha) { stroke.setAlpha(alpha); fill.setAlpha(alpha); }
        @Override public void setColorFilter(ColorFilter cf) { stroke.setColorFilter(cf); fill.setColorFilter(cf); }
        @Override public int getOpacity() { return PixelFormat.TRANSLUCENT; }
    }
}
