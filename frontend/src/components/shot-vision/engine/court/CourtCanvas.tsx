import { useEffect, useMemo, useRef, useState } from "react";
import { ZONES, type GameContext, type HeatmapPoint, type Player, type ZoneResult } from "@/lib/shot-vision-data";
import {
  COURT_AREA_H, COURT_CH, COURT_CW, FIELD_REACH, HEAT_RAMP, LEGEND_BG, LEGEND_H,
  courtToCanvas, heatColor, heatSwatch,
} from "./geometry";
import { drawMatchupBadge, useFontsReady, useHeadshot } from "./badgeDrawing";
import { drawCourtLines, drawHardwood, twoPointArea } from "./courtDrawing";
import { ShotDetail } from "./ShotDetail";

export function CourtCanvas({ bestKey, results, heatmapPoints, showProb, attacker, defender, season, context, selected, setSelected }: { bestKey: string; results: ZoneResult[]; heatmapPoints: HeatmapPoint[]; showProb: boolean; attacker: Player; defender: Player; season: string; context: GameContext; selected: number | null; setSelected: (i: number | null) => void }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  // Click-to-inspect. Every grid point already carries its shot type,
  // distance and model outputs; before this they were only ever aggregated
  // into the heat field, so a specific shot could be seen but not read.
  // Lifted up to ResultsOutput (see there) so the ranked zone cards can
  // open the same panel a direct court click does.

  // Both players, on the floor. Without them the top of the court is a large
  // empty stretch of boards, and the chart carries no reminder of whose
  // matchup it is once you have scrolled the inputs off screen.
  const attackerImg = useHeadshot(attacker.headshotUrl);
  const defenderImg = useHeadshot(defender.headshotUrl);
  const fontsReady = useFontsReady();
  const [nearCursor, setNearCursor] = useState(false);

  // Canvas-space position of every point, computed once per result set and
  // reused for hit-testing so a click never re-runs the field interpolation.
  const plotted = useMemo(
    () => heatmapPoints.map((pt) => ({ pt, ...courtToCanvas(pt.loc_x, pt.loc_y) })),
    [heatmapPoints]
  );

  // A new run replaces the grid, so any previous pick is meaningless.
  useEffect(() => { setSelected(null); }, [heatmapPoints, setSelected]);

  useEffect(() => {
    if (selected === null) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setSelected(null); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [selected, setSelected]);

  // The canvas is 400px internally but rendered at width:100%, so pointer
  // coordinates have to be mapped through the displayed size, not the buffer.
  const toCanvasSpace = (e: { clientX: number; clientY: number }) => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    return {
      x: ((e.clientX - rect.left) / rect.width) * COURT_CW,
      y: ((e.clientY - rect.top) / rect.height) * COURT_CH,
    };
  };

  // Matching the field's reach means click coverage equals painted coverage:
  // if a spot shows heat it is selectable, and bare floor still clears.
  // Mid-range samples sit up to 24px apart, so a tighter radius left dead
  // patches in the middle of bright blobs.
  const HIT_RADIUS = FIELD_REACH;
  const nearestTo = (x: number, y: number) => {
    let bestIdx = -1;
    let bestD2 = HIT_RADIUS * HIT_RADIUS;
    for (let i = 0; i < plotted.length; i++) {
      const dx = plotted[i].x - x;
      const dy = plotted[i].y - y;
      const d2 = dx * dx + dy * dy;
      if (d2 <= bestD2) { bestD2 = d2; bestIdx = i; }
    }
    return bestIdx;
  };

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const c = toCanvasSpace(e);
    if (!c) return;
    const i = nearestTo(c.x, c.y);
    // Clicking bare floor clears, so the card is never stuck open.
    setSelected(i >= 0 ? i : null);
  };

  const handleMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const c = toCanvasSpace(e);
    setNearCursor(!!c && nearestTo(c.x, c.y) >= 0);
  };

  // Centroid (in canvas px) of each zone's real grid points — used both to
  // place the aggregate EP/probability label and to anchor the best-zone
  // pulse ring, so both track the actual shot locations instead of
  // hand-picked coordinates.
  const centroids = useMemo(() => {
    const sums: Record<string, { sx: number; sy: number; n: number }> = {};
    for (const p of heatmapPoints) {
      const c = courtToCanvas(p.loc_x, p.loc_y);
      const s = sums[p.zone] || (sums[p.zone] = { sx: 0, sy: 0, n: 0 });
      s.sx += c.x;
      s.sy += c.y;
      s.n += 1;
    }
    const out: Record<string, { x: number; y: number }> = {};
    for (const [zone, s] of Object.entries(sums)) {
      out[zone] = { x: s.sx / s.n, y: s.sy / s.n };
    }
    return out;
  }, [heatmapPoints]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    // Canvas size
    const cw = COURT_CW;
    const ch = COURT_CH;

    // Filled in by the field pass, read by the legend so the scale ticks
    // show the values actually on screen rather than invented endpoints.
    let heatScale: { lo: number; hi: number } | null = null;

    drawHardwood(ctx, ch);

    // ── STEP 2: SHOT-QUALITY FIELD ────────────────────────────────────────
    //
    // An earlier implementation splatted one additive radial blob per grid
    // point with `globalCompositeOperation = "screen"`. Overlapping blobs SUM,
    // so brightness tracked how densely the backend happened to sample a
    // region, not how good the shot was — mid-range (12 angles x 4 radii) blazed
    // while the corners (4 x 5, and far apart) stayed dim regardless of their
    // actual value. Per-zone blob radii were then hand-tuned to paper over the
    // gaps, which is a fix for the symptom.
    //
    // This computes a genuine scalar field instead: at each cell, a
    // distance-WEIGHTED AVERAGE (Shepard / inverse-distance interpolation) of
    // the nearby grid points. An average is invariant to how many points sit
    // nearby, so density drops out and brightness means value. No per-zone
    // tuning constants remain.
    const values = heatmapPoints.map((p) => (showProb ? p.make_probability : p.expected_points));

    if (values.length > 0) {
      // Which side of the three-point line each sample is on: a shot's value
      // jumps there (two points to three), so the field is built for each
      // side from that side's samples only and painted inside its own area.
      // One field smoothed straight across the line blended a long two into a
      // corner three, and the most important line on the floor vanished from
      // the data.
      const pts = heatmapPoints.map((p, i) => {
        const c = courtToCanvas(p.loc_x, p.loc_y);
        return { x: c.x, y: c.y, v: values[i], three: p.shot_type.startsWith("3") };
      });

      // Computed on a coarse lattice and upscaled with the browser's bilinear
      // smoothing — visually identical to per-pixel work at a fraction of the
      // cost, and the field is smooth by construction anyway.
      const CELL = 4;
      const gw = Math.ceil(cw / CELL);
      const gh = Math.ceil(ch / CELL);

      // Interpolation falloff. Also the honesty control: past this radius from
      // any real sample the field fades out rather than inventing values for
      // parts of the floor nobody shoots from.
      const REACH = FIELD_REACH;
      // Total kernel weight at which the field is fully opaque. Below it the
      // field fades out, so thinly-sampled edges of the court recede instead
      // of asserting a value.
      const WEIGHT_FULL = 1.6;
      // Gaussian weight — smoother than 1/d^2, and it cannot blow up when a
      // cell lands exactly on a sample.
      const weight = (d2: number) => Math.exp(-d2 / (2 * (REACH / 2.2) ** 2));

      // Distance-weighted average of one side's samples (Shepard
      // interpolation): an average is invariant to how densely the backend
      // sampled a region, so brightness means value, not grid density.
      const sideValue = (px: number, py: number, three: boolean, reach: number) => {
        let wsum = 0;
        let vsum = 0;
        for (const pt of pts) {
          if (pt.three !== three) continue;
          const d2 = (px - pt.x) ** 2 + (py - pt.y) ** 2;
          if (d2 > reach * reach) continue;
          const w = weight(d2);
          wsum += w;
          vsum += w * pt.v;
        }
        return wsum > 0 ? vsum / wsum : NaN;
      };

      const inside = twoPointArea();
      // PASS 1 — interpolate both sides everywhere (so the blur has real
      // values to spread right up to the line before the clip cuts it), and
      // the fade from ALL nearby samples, as before: how far the field
      // reaches is about where anyone shoots, not which side of the line.
      // The ramp is scaled to the values actually shown, each cell's own
      // side: averaging pulls peaks in, so scaling to the raw points left the
      // top of the ramp unreached and the legend promising a colour that
      // never appeared.
      const twoValue = new Float32Array(gw * gh).fill(NaN);
      const threeValue = new Float32Array(gw * gh).fill(NaN);
      const cellAlpha = new Float32Array(gw * gh);
      let lo = Infinity;
      let hi = -Infinity;

      for (let gy = 0; gy < gh; gy++) {
        for (let gx = 0; gx < gw; gx++) {
          const px = gx * CELL + CELL / 2;
          const py = gy * CELL + CELL / 2;

          let wsum = 0;
          for (const pt of pts) {
            const d2 = (px - pt.x) ** 2 + (py - pt.y) ** 2;
            if (d2 <= REACH * REACH) wsum += weight(d2);
          }
          if (wsum <= 0) continue;
          const cell = gy * gw + gx;

          // Fade on TOTAL weight rather than distance to the nearest sample:
          // nearest-distance gives every point its own circular cutoff and a
          // scalloped, bubbly edge, where total weight decays smoothly and
          // follows the shape of the sampled region. Cubed so the field dies
          // off quickly past the last real sample instead of flooding the
          // upper half of the court with colour nobody earned.
          const edge = Math.max(0, Math.min(1, wsum / WEIGHT_FULL));
          cellAlpha[cell] = edge * edge * edge;

          // Near the line a side can have no sample within reach (the far
          // side's spots are the close ones): look twice as far before
          // leaving it blank.
          for (const three of [false, true]) {
            let v = sideValue(px, py, three, REACH);
            if (Number.isNaN(v)) v = sideValue(px, py, three, REACH * 2);
            (three ? threeValue : twoValue)[cell] = v;
          }

          const own = ctx.isPointInPath(inside, px, py) ? twoValue[cell] : threeValue[cell];
          if (cellAlpha[cell] > 0.02 && !Number.isNaN(own)) {
            if (own < lo) lo = own;
            if (own > hi) hi = own;
          }
        }
      }

      if (!isFinite(lo) || !isFinite(hi)) { lo = 0; hi = 1; }
      if (hi - lo < 1e-6) { lo -= 0.05; hi += 0.05; }

      // PASS 2 — colourise each side against the range the field spans.
      const colourise = (vals: Float32Array) => {
        const img = ctx.createImageData(gw, gh);
        for (let cell = 0; cell < vals.length; cell++) {
          const value = vals[cell];
          if (Number.isNaN(value)) continue;
          const { r, g, b } = heatColor((value - lo) / (hi - lo));
          const idx = cell * 4;
          img.data[idx] = r;
          img.data[idx + 1] = g;
          img.data[idx + 2] = b;
          // Multiply preserves the grain at any alpha, so the field no longer
          // has to be held back to keep the boards visible.
          img.data[idx + 3] = Math.round(246 * cellAlpha[cell]);
        }
        return img;
      };

      // Each side blurred on its own, then clipped to its own area: soft
      // within a side, a clean edge at the line.
      const outside = new Path2D();
      outside.rect(0, 0, cw, ch);
      outside.addPath(inside);
      const paintSide = (img: ImageData, clip: () => void) => {
        const tmp = document.createElement("canvas");
        tmp.width = gw;
        tmp.height = gh;
        tmp.getContext("2d")!.putImageData(img, 0, 0);
        ctx.save();
        clip();
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = "high";
        // The extra blur is what makes the blobs read as organic rather than
        // as an upscaled lattice. Applied to the field only, before the lines
        // are drawn, so the court markings stay crisp on top.
        ctx.filter = "blur(3.5px)";
        ctx.globalCompositeOperation = "multiply";
        ctx.drawImage(tmp, 0, 0, cw, ch);
        ctx.restore();
      };
      paintSide(colourise(twoValue), () => ctx.clip(inside));
      paintSide(colourise(threeValue), () => ctx.clip(outside, "evenodd"));

      heatScale = { lo, hi };
    }

    // ── STEP 3: COURT LINES ── (courtDrawing.ts)
    drawCourtLines(ctx);

    // The floor varnish and the per-zone EP numbers that used to be painted
    // here are both gone. The varnish was a wood effect with nothing left to
    // sit on, and stamping values onto the surface is the least SofaScore
    // thing on the chart — clicking a spot now gives the full readout, which
    // is strictly more information than five numbers baked into the image.

    // ── STEP 5b: MATCHUP BADGES ───────────────────────────────────────────
    // Backcourt corners: the two areas of floor the heat field never reaches,
    // since nobody shoots from there. Gold left / red right is the same
    // attacker/defender convention the rest of the page uses.
    const BADGE_R = 21;
    const BADGE_Y = 36;
    drawMatchupBadge(ctx, { cx: 14 + BADGE_R, cy: BADGE_Y, r: BADGE_R, side: "left", accent: "#C9A84C", ink: "#6B4E0A", role: "ATTACKER", name: attacker.name, img: attackerImg });
    drawMatchupBadge(ctx, { cx: cw - 14 - BADGE_R, cy: BADGE_Y, r: BADGE_R, side: "right", accent: "#DC2626", ink: "#8A1512", role: "DEFENDER", name: defender.name, img: defenderImg });

    // ── STEP 6: SCALE LEGEND ──────────────────────────────────────────────
    // An earlier legend was a bare gradient labelled "LOW EP" / "HIGH EP",
    // which tells a reader the direction but not the magnitude — two players'
    // charts looked identical whether they differed by 0.02 expected points
    // or 0.6. Heat is a multi-hue ramp, and the house rule is that it always
    // ships with a scale, so this one carries the real endpoints and midpoint.
    ctx.fillStyle = LEGEND_BG;
    ctx.fillRect(0, COURT_AREA_H, cw, LEGEND_H);

    const barX = 80;
    const barW = cw - barX * 2;
    const barY = COURT_AREA_H + 12;

    const legGrad = ctx.createLinearGradient(barX, barY, barX + barW, barY);
    for (let i = 0; i < HEAT_RAMP.length; i++) {
      const [r, g, b] = HEAT_RAMP[i];
      legGrad.addColorStop(i / (HEAT_RAMP.length - 1), heatSwatch(r, g, b));
    }
    ctx.fillStyle = legGrad;
    ctx.fillRect(barX, barY, barW, 6);

    ctx.font = "9px JetBrains Mono, monospace";
    ctx.fillStyle = "#9BA8A0";
    ctx.textBaseline = "top";

    const fmt = (v: number) => (showProb ? `${Math.round(v * 100)}%` : v.toFixed(2));
    if (heatScale) {
      ctx.textAlign = "left";
      ctx.fillText(fmt(heatScale.lo), barX, barY + 11);
      ctx.textAlign = "center";
      ctx.fillText(fmt((heatScale.lo + heatScale.hi) / 2), barX + barW / 2, barY + 11);
      ctx.textAlign = "right";
      ctx.fillText(fmt(heatScale.hi), barX + barW, barY + 11);
    }

    // One label, right-aligned into the gutter left of the bar. An earlier
    // version also drew "COLD" at x=8, which overlapped this text.
    ctx.textAlign = "right";
    ctx.fillStyle = "#71807A";
    ctx.fillText(showProb ? "MAKE %" : "EXP. PTS", barX - 10, barY + 11);

  }, [results, heatmapPoints, centroids, showProb, attacker, defender, attackerImg, defenderImg, fontsReady]);

  // STEP 7 - BEST ZONE PULSE RING, anchored to the real centroid of that
  // zone's grid points (falls back to a rough manual position if missing).
  const ringFallback: Record<string, { x: number; y: number }> = {
    restrictedArea: { x: 200, y: 318 },
    paintNonRA: { x: 200, y: 230 },
    leftCorner3: { x: 32, y: 310 },
    rightCorner3: { x: 368, y: 310 },
    aboveBreak3: { x: 200, y: 100 },
    midRange: { x: 200, y: 250 },
  };
  const bestZone = ZONES.find((z) => z.key === bestKey);
  const ring = (bestZone && centroids[bestZone.label]) ?? ringFallback[bestKey];
  const sel = selected !== null ? plotted[selected] : null;

  // The ranked zone cards below the court can also set `selected`, but this
  // panel renders right after the canvas — scrolled well above where a
  // click on the #2 or #3 card happened. Without this, picking one of
  // those looked like nothing happened.
  const detailRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (selected !== null) detailRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [selected]);

  return (
    <>
    <div style={{ position: "relative", width: "100%", borderRadius: 3, overflow: "hidden", border: "1px solid rgba(255,255,255,0.05)" }}>
      <style>{`
        @keyframes pulseRing {
          0%, 100% { opacity: 1; transform: translate(-50%, -50%) scale(1); box-shadow: 0 0 8px #C9A84C; }
          50% { opacity: 0; transform: translate(-50%, -50%) scale(1.6); box-shadow: 0 0 24px #C9A84C; }
        }
      `}</style>
      <canvas
        ref={canvasRef}
        width={COURT_CW}
        height={COURT_CH}
        onClick={handleClick}
        onMouseMove={handleMove}
        onMouseLeave={() => setNearCursor(false)}
        role="img"
        aria-label={`Shot quality map for ${attacker.name} against ${defender.name}. Click a spot on the floor for that shot's numbers.`}
        style={{ width: "100%", height: "auto", display: "block", cursor: nearCursor ? "pointer" : "default" }}
      />
      {ring && (
        <div style={{
          position: "absolute",
          left: `${(ring.x / COURT_CW) * 100}%`,
          top: `${(ring.y / COURT_CH) * 100}%`,
          width: 44, height: 44,
          borderRadius: "50%",
          border: "2px solid #C9A84C",
          pointerEvents: "none",
          transformOrigin: "top left",
          animation: "pulseRing 2s ease-in-out infinite"
        }} />
      )}
      {sel && (
        <div style={{
          position: "absolute",
          left: `${(sel.x / COURT_CW) * 100}%`,
          top: `${(sel.y / COURT_CH) * 100}%`,
          width: 16, height: 16,
          marginLeft: -8, marginTop: -8,
          borderRadius: "50%",
          border: "2px solid #FFFFFF",
          boxShadow: "0 0 0 2px rgba(0,0,0,0.55), 0 0 12px rgba(255,255,255,0.5)",
          pointerEvents: "none",
        }} />
      )}
    </div>
    {sel && (
      <div ref={detailRef}>
      <ShotDetail
        point={sel.pt}
        attacker={attacker}
        defender={defender}
        showProb={showProb}
        season={season}
        context={context}
        onClose={() => setSelected(null)}
      />
      </div>
    )}
    </>
  );
}
