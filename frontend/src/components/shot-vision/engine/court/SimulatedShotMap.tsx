import { useEffect, useMemo, useRef, useState } from "react";
import { ZONES, type GameContext, type HeatmapPoint, type Player } from "@/lib/shot-vision-data";
import { SHOTS_PER_GAME, seedFrom, shotModel, simulate } from "@/lib/shot-simulation";
import { ZONE_SHORT } from "@/lib/shot-maps";
import { type ShotFilter, ShotReplay } from "@/components/stat-engine/ShotReplay";
import { COURT_CH, COURT_CW, courtToCanvas } from "./geometry";
import { drawMatchupBadge, useFontsReady, useHeadshot } from "./badgeDrawing";
import { ShotDetail } from "./ShotDetail";

// The engine court's second view, next to the heat map: the matchup played
// out from the model's own predictions (lib/shot-simulation.ts) and replayed
// shot by shot. No real shots are involved, so the floor
// carries a SIMULATED tag, and the panel under it sets the simulated result
// against what the model expects. Clicking a shot opens the same detail panel
// clicking the heat map does.

const SIZES = {
  game: { games: 1, label: "1 GAME" },
  season: { games: 25, label: "25 GAMES" },
} as const;
type Size = keyof typeof SIZES;

const MONO = "'JetBrains Mono', monospace";
const GOLD = "#C9A84C";
const MADE = "#16A34A";
const MISSED = "#DC2626";
const HIT_RADIUS = 9;

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

function Pills<T extends string>({
  value,
  onChange,
  options,
}: {
  value: T;
  onChange: (v: T) => void;
  options: { value: T; label: string }[];
}) {
  return (
    <div
      style={{
        display: "flex",
        background: "#111118",
        borderRadius: 20,
        padding: 4,
        width: "fit-content",
        border: "1px solid rgba(255,255,255,0.05)",
      }}
    >
      {options.map((o) => {
        const on = o.value === value;
        return (
          <button
            key={o.value}
            onClick={() => onChange(o.value)}
            aria-pressed={on}
            style={{
              background: on ? GOLD : "transparent",
              color: on ? "#000" : "#64748b",
              border: "none",
              padding: "4px 12px",
              borderRadius: 16,
              fontFamily: MONO,
              fontSize: 10,
              fontWeight: 700,
              cursor: "pointer",
              transition: "all 0.2s",
            }}
          >
            {o.label}
          </button>
        );
      })}
    </div>
  );
}

function ActionButton({ onClick, children }: { onClick: () => void; children: string }) {
  return (
    <button
      onClick={onClick}
      style={{
        background: "transparent",
        border: "1px solid rgba(201,168,76,0.35)",
        borderRadius: 3,
        color: GOLD,
        padding: "5px 11px",
        fontFamily: MONO,
        fontSize: 10,
        letterSpacing: "0.16em",
        cursor: "pointer",
      }}
    >
      {children}
    </button>
  );
}

export function SimulatedShotMap({
  heatmapPoints,
  attacker,
  defender,
  season,
  context,
  showProb,
  selected,
  setSelected,
}: {
  heatmapPoints: HeatmapPoint[];
  attacker: Player;
  defender: Player;
  season: string;
  context: GameContext;
  showProb: boolean;
  selected: number | null;
  setSelected: (i: number | null) => void;
}) {
  const model = useMemo(() => shotModel(heatmapPoints), [heatmapPoints]);
  const [size, setSize] = useState<Size>("game");
  const [filter, setFilter] = useState<ShotFilter>("all");
  // Which game of this matchup: the same inputs always replay game 0 first.
  const [roll, setRoll] = useState(0);
  const [replay, setReplay] = useState(0);
  useEffect(() => {
    setRoll(0);
  }, [heatmapPoints]);

  const contextKey = `${context.quarter}|${context.timeRemaining}|${context.scoreDiff}|${context.homeAway}|${context.secondaryDefenderId ?? ""}`;
  const sim = useMemo(
    () =>
      model
        ? simulate(
            heatmapPoints,
            model,
            SIZES[size].games,
            seedFrom(`${attacker.id}|${defender.id}|${season}|${contextKey}|${size}|${roll}`),
          )
        : null,
    [model, heatmapPoints, size, attacker.id, defender.id, season, contextKey, roll],
  );
  const single = SIZES[size].games === 1;
  const replayData = useMemo(
    () => sim && { shots: sim.shots, attempts: sim.attempts, games: single ? 4 : sim.games },
    [sim, single],
  );

  // ── Badges and the SIMULATED tag, over the replay ─────────────────────────
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const attackerImg = useHeadshot(attacker.headshotUrl);
  const defenderImg = useHeadshot(defender.headshotUrl);
  const fontsReady = useFontsReady();
  useEffect(() => {
    const ctx = overlayRef.current?.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, COURT_CW, COURT_CH);
    // The heat map's placement (CourtCanvas.tsx), so the toggle doesn't move them.
    const r = 21;
    const y = 36;
    drawMatchupBadge(ctx, {
      cx: 14 + r,
      cy: y,
      r,
      side: "left",
      accent: GOLD,
      ink: "#6B4E0A",
      role: "ATTACKER",
      name: attacker.name,
      img: attackerImg,
    });
    drawMatchupBadge(ctx, {
      cx: COURT_CW - 14 - r,
      cy: y,
      r,
      side: "right",
      accent: MISSED,
      ink: "#8A1512",
      role: "DEFENDER",
      name: defender.name,
      img: defenderImg,
    });
    const label = "SIMULATED";
    ctx.font = "700 9px JetBrains Mono, monospace";
    const w = ctx.measureText(label).width + 18;
    const x0 = COURT_CW / 2 - w / 2;
    ctx.beginPath();
    ctx.roundRect(x0, 12, w, 18, 9);
    ctx.fillStyle = "rgba(21,17,13,0.82)";
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = "rgba(201,168,76,0.7)";
    ctx.stroke();
    ctx.fillStyle = GOLD;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(label, COURT_CW / 2, 21.5);
  }, [attacker.name, defender.name, attackerImg, defenderImg, fontsReady]);

  // ── Click a shot for its numbers ──────────────────────────────────────────
  const plotted = useMemo(
    () =>
      sim
        ? sim.shots.map(([x, y, made], i) => ({
            ...courtToCanvas(x, y),
            made: made === 1,
            point: sim.pointIndex[i],
          }))
        : [],
    [sim],
  );
  const [picked, setPicked] = useState<number | null>(null);
  useEffect(() => {
    setPicked(null);
  }, [sim]);
  const [nearCursor, setNearCursor] = useState(false);
  const wrapRef = useRef<HTMLDivElement>(null);

  const shotAt = (e: { clientX: number; clientY: number }) => {
    const rect = wrapRef.current?.getBoundingClientRect();
    if (!rect?.width) return -1;
    const x = ((e.clientX - rect.left) / rect.width) * COURT_CW;
    const y = ((e.clientY - rect.top) / rect.height) * COURT_CH;
    let best = -1;
    let bestD2 = HIT_RADIUS * HIT_RADIUS;
    plotted.forEach((s, i) => {
      if (filter !== "all" && s.made !== (filter === "made")) return;
      const d2 = (s.x - x) ** 2 + (s.y - y) ** 2;
      if (d2 <= bestD2) {
        bestD2 = d2;
        best = i;
      }
    });
    return best;
  };

  useEffect(() => {
    if (selected === null) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setSelected(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [selected, setSelected]);

  const detailRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (selected !== null)
      detailRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [selected]);

  if (!model || !sim || !replayData) {
    return (
      <div
        style={{
          fontFamily: MONO,
          fontSize: 11,
          color: "#a8a29e",
          lineHeight: 1.6,
          background: "#111118",
          border: "1px solid rgba(255,255,255,0.05)",
          borderRadius: 3,
          padding: "18px 16px",
        }}
      >
        No predicted shot diet for this matchup — the engine's attainability model isn't loaded, so
        there is nothing to simulate. The heat map still shows how good each shot is.
      </div>
    );
  }

  // The ring sits on the clicked shot, or on the grid point a ranked zone
  // card below picked.
  const ring =
    picked !== null && plotted[picked]?.point === selected
      ? plotted[picked]
      : selected !== null && heatmapPoints[selected]
        ? courtToCanvas(heatmapPoints[selected].loc_x, heatmapPoints[selected].loc_y)
        : null;

  const simPoints = sim.shots.reduce(
    (s, [, , made], i) =>
      s + (made ? (heatmapPoints[sim.pointIndex[i]].shot_type.startsWith("3") ? 3 : 2) : 0),
    0,
  );
  const byZone = new Map<string, { fga: number; fgm: number }>();
  sim.shots.forEach(([, , made], i) => {
    const zone = heatmapPoints[sim.pointIndex[i]].zone;
    const z = byZone.get(zone) ?? { fga: 0, fgm: 0 };
    z.fga += 1;
    z.fgm += made;
    byZone.set(zone, z);
  });
  const modelZone = new Map(model.zones.map((z) => [z.zone, z]));
  const th: React.CSSProperties = {
    fontFamily: MONO,
    fontSize: 9,
    color: "#64748b",
    letterSpacing: "0.14em",
    fontWeight: 400,
    padding: "6px 6px",
    textAlign: "right",
    whiteSpace: "nowrap",
  };
  const td: React.CSSProperties = {
    fontFamily: MONO,
    fontSize: 11.5,
    color: "#CBD5E1",
    padding: "7px 6px",
    textAlign: "right",
    borderTop: "1px solid rgba(255,255,255,0.04)",
    whiteSpace: "nowrap",
  };

  return (
    <>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          gap: 10,
          flexWrap: "wrap",
        }}
      >
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <Pills
            value={size}
            onChange={setSize}
            options={(Object.keys(SIZES) as Size[]).map((k) => ({
              value: k,
              label: SIZES[k].label,
            }))}
          />
          <Pills
            value={filter}
            onChange={setFilter}
            options={[
              { value: "all", label: "ALL" },
              { value: "made", label: "MAKES" },
              { value: "missed", label: "MISSES" },
            ]}
          />
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          <ActionButton onClick={() => setReplay((n) => n + 1)}>↻ REPLAY</ActionButton>
          <ActionButton onClick={() => setRoll((n) => n + 1)}>
            {single ? "NEW GAME" : "NEW RUN"}
          </ActionButton>
        </div>
      </div>

      <div
        ref={wrapRef}
        onClick={(e) => {
          const i = shotAt(e);
          setPicked(i >= 0 ? i : null);
          setSelected(i >= 0 ? plotted[i].point : null);
        }}
        onMouseMove={(e) => setNearCursor(shotAt(e) >= 0)}
        onMouseLeave={() => setNearCursor(false)}
        style={{
          position: "relative",
          width: "100%",
          borderRadius: 3,
          overflow: "hidden",
          border: "1px solid rgba(255,255,255,0.05)",
          cursor: nearCursor ? "pointer" : "default",
        }}
      >
        <ShotReplay
          data={replayData}
          filter={filter}
          unit={single ? "period" : "game"}
          perShotMs={single ? 250 : 7}
          replayToken={replay}
          showReplayButton={false}
          label={`Simulated shot map: ${sim.attempts} shots by ${attacker.name} against ${defender.name}, played out from the model's predictions. Click a shot for its numbers.`}
        />
        <canvas
          ref={overlayRef}
          width={COURT_CW}
          height={COURT_CH}
          aria-hidden
          style={{
            position: "absolute",
            inset: 0,
            width: "100%",
            height: "100%",
            pointerEvents: "none",
          }}
        />
        {ring && (
          <div
            style={{
              position: "absolute",
              left: `${(ring.x / COURT_CW) * 100}%`,
              top: `${(ring.y / COURT_CH) * 100}%`,
              width: 16,
              height: 16,
              marginLeft: -8,
              marginTop: -8,
              borderRadius: "50%",
              border: "2px solid #FFFFFF",
              boxShadow: "0 0 0 2px rgba(0,0,0,0.55), 0 0 12px rgba(255,255,255,0.5)",
              pointerEvents: "none",
            }}
          />
        )}
      </div>

      <div
        style={{
          background: "#111118",
          border: "1px solid rgba(255,255,255,0.05)",
          borderRadius: 3,
          padding: "14px 16px",
        }}
      >
        <div style={{ fontFamily: MONO, fontSize: 10, color: GOLD, letterSpacing: "0.3em" }}>
          SIMULATED · {SIZES[size].label} · {sim.attempts.toLocaleString()} SHOTS
        </div>
        <div
          style={{
            display: "flex",
            alignItems: "baseline",
            columnGap: 22,
            rowGap: 6,
            flexWrap: "wrap",
            marginTop: 8,
          }}
        >
          <div
            style={{
              fontFamily: "'Bebas Neue', sans-serif",
              fontSize: 40,
              lineHeight: 1,
              color: "#F0F0F0",
            }}
          >
            {sim.makes}
            <span style={{ color: "#64748b", fontSize: 26 }}> / {sim.attempts}</span>
          </div>
          <div style={{ fontFamily: MONO, fontSize: 12, color: "#CBD5E1" }}>
            {pct(sim.makes / sim.attempts)} · {simPoints} pts
          </div>
          <div style={{ fontFamily: MONO, fontSize: 11, color: "#94A3B8" }}>
            MODEL EXPECTS{" "}
            <span style={{ color: "#F0F0F0" }}>
              {(model.expectedFgPct * sim.attempts).toFixed(1)}
            </span>{" "}
            makes · {pct(model.expectedFgPct)} ·{" "}
            {(model.expectedPointsPerShot * sim.attempts).toFixed(1)} pts
          </div>
        </div>
        <div
          style={{
            fontFamily: "'Inter', sans-serif",
            fontSize: 12,
            color: "#94A3B8",
            lineHeight: 1.55,
            marginTop: 8,
            maxWidth: 640,
          }}
        >
          Played out from the model, not real shots: each shot's zone follows the predicted shot
          diet for this matchup, its spot is spread within the zone, and it goes in at that spot's
          predicted make %. {SHOTS_PER_GAME} shots stand for a game; over 25 games the luck evens
          out and the dots settle into the model's own picture.
        </div>

        <div style={{ overflowX: "auto", marginTop: 12 }}>
          <table style={{ borderCollapse: "collapse", width: "100%" }}>
            <thead>
              <tr>
                <th style={th} />
                <th
                  colSpan={2}
                  style={{ ...th, color: GOLD, borderBottom: "1px solid rgba(201,168,76,0.25)" }}
                >
                  MODEL
                </th>
                <th
                  colSpan={2}
                  style={{
                    ...th,
                    color: "#CBD5E1",
                    borderBottom: "1px solid rgba(255,255,255,0.12)",
                  }}
                >
                  SIMULATED
                </th>
              </tr>
              <tr>
                <th style={{ ...th, textAlign: "left" }}>ZONE</th>
                <th style={th}>SHARE</th>
                <th style={th}>FG%</th>
                <th style={th}>SHOTS</th>
                <th style={th}>FG%</th>
              </tr>
            </thead>
            <tbody>
              {ZONES.map((zone) => {
                const m = modelZone.get(zone.label);
                const s = byZone.get(zone.label);
                if (!m && !s) return null;
                const simPct = s && s.fga ? s.fgm / s.fga : null;
                return (
                  <tr key={zone.key}>
                    <td
                      style={{
                        ...td,
                        textAlign: "left",
                        fontFamily: "'Inter', sans-serif",
                        fontSize: 12.5,
                        color: "#E2E8F0",
                        whiteSpace: "normal",
                      }}
                    >
                      {ZONE_SHORT[zone.label] ?? zone.label}
                    </td>
                    <td style={td}>{m ? pct(m.share) : "—"}</td>
                    <td style={td}>{m ? pct(m.fgPct) : "—"}</td>
                    <td style={td}>{s ? `${s.fgm}/${s.fga}` : "0/0"}</td>
                    {/* Coloured against the model only once a few shots
                        back it: 1-for-3 says nothing. */}
                    <td
                      style={{
                        ...td,
                        color:
                          simPct == null || !m || s!.fga < 5
                            ? "#64748b"
                            : simPct >= m.fgPct
                              ? MADE
                              : MISSED,
                      }}
                    >
                      {simPct == null ? "—" : pct(simPct)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {selected !== null && heatmapPoints[selected] && (
        <div ref={detailRef}>
          <ShotDetail
            point={heatmapPoints[selected]}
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
