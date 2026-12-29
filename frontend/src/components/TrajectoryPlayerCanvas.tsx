import React, { useEffect, useRef, useState } from 'react';
import { Pause, Play, RotateCcw } from 'lucide-react';
import type { TrajectoriesPayload } from '../types/draw';

interface Props {
  baseImageSrc?: string;
  trajectories: TrajectoriesPayload;
  colorByOrder: boolean;
  showTravelLines: boolean;
}

function orderColor(frac: number): string {
  const stops: Array<[number, [number, number, number]]> = [
    [0.0, [56, 189, 248]],
    [0.35, [34, 211, 238]],
    [0.6, [52, 211, 153]],
    [0.82, [251, 191, 36]],
    [1.0, [248, 113, 113]],
  ];
  const f = Math.max(0, Math.min(1, frac));
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (f <= t1) {
      const u = (f - t0) / Math.max(1e-6, t1 - t0);
      const r = Math.round(c0[0] + (c1[0] - c0[0]) * u);
      const g = Math.round(c0[1] + (c1[1] - c0[1]) * u);
      const b = Math.round(c0[2] + (c1[2] - c0[2]) * u);
      return `rgb(${r},${g},${b})`;
    }
  }
  return 'rgb(248,113,113)';
}

export const TrajectoryPlayerCanvas: React.FC<Props> = ({
  baseImageSrc,
  trajectories,
  colorByOrder,
  showTravelLines,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const bgImgRef = useRef<HTMLImageElement | null>(null);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(2.5);
  const [currentTimeMs, setCurrentTimeMs] = useState(0);
  const [bgLoadedTick, setBgLoadedTick] = useState(0);

  const totalDuration = Math.max(1, trajectories.total_duration_ms || 1);

  useEffect(() => {
    setCurrentTimeMs(0);
    setPlaying(true);
  }, [trajectories.document_id, trajectories.total_strokes, trajectories.total_duration_ms]);

  useEffect(() => {
    if (!baseImageSrc) {
      bgImgRef.current = null;
      setBgLoadedTick((v) => v + 1);
      return;
    }
    const img = new Image();
    img.onload = () => {
      bgImgRef.current = img;
      setBgLoadedTick((v) => v + 1);
    };
    img.src = baseImageSrc;
  }, [baseImageSrc]);

  useEffect(() => {
    if (!playing) return;
    let rafId = 0;
    let lastTs = performance.now();
    const step = (now: number) => {
      const dt = (now - lastTs) * speed;
      lastTs = now;
      setCurrentTimeMs((prev) => {
        const next = prev + dt;
        if (next >= totalDuration) {
          setPlaying(false);
          return totalDuration;
        }
        return next;
      });
      rafId = requestAnimationFrame(step);
    };
    rafId = requestAnimationFrame(step);
    return () => cancelAnimationFrame(rafId);
  }, [playing, speed, totalDuration]);

  // Render trajectories up to currentTimeMs
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = trajectories.width || 1000;
    const h = trajectories.height || 1350;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    ctx.clearRect(0, 0, w, h);
    if (bgImgRef.current) {
      ctx.save();
      ctx.globalAlpha = colorByOrder ? 0.55 : 0.96;
      ctx.drawImage(bgImgRef.current, 0, 0, w, h);
      ctx.restore();
    } else {
      ctx.fillStyle = '#faf9f5';
      ctx.fillRect(0, 0, w, h);
    }

    const strokes = trajectories.strokes || [];
    const totalStrokes = Math.max(1, strokes.length - 1);
    let penTip: [number, number] | null = null;
    let prevEnd: [number, number] | null = null;

    for (let s = 0; s < strokes.length; s++) {
      const st = strokes[s];
      if (st.start_time_ms > currentTimeMs) break;
      const pts = st.points_px;
      if (pts.length < 2) continue;

      if (showTravelLines && prevEnd) {
        ctx.save();
        ctx.setLineDash([5, 5]);
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.55)';
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(prevEnd[0], prevEnd[1]);
        ctx.lineTo(pts[0][0], pts[0][1]);
        ctx.stroke();
        ctx.restore();
      }

      const strokeCol = colorByOrder ? orderColor(s / totalStrokes) : st.color_hex;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';

      let lastDrawn: [number, number] = [pts[0][0], pts[0][1]];
      for (let i = 1; i < pts.length; i++) {
        const p0 = pts[i - 1];
        const p1 = pts[i];
        if (p0[3] > currentTimeMs) break;
        let xEnd = p1[0];
        let yEnd = p1[1];
        if (p1[3] > currentTimeMs && p1[3] > p0[3]) {
          const frac = Math.max(0, Math.min(1, (currentTimeMs - p0[3]) / (p1[3] - p0[3])));
          xEnd = p0[0] + (p1[0] - p0[0]) * frac;
          yEnd = p0[1] + (p1[1] - p0[1]) * frac;
        }
        const pressure = (p0[2] + p1[2]) * 0.5;
        ctx.beginPath();
        ctx.moveTo(p0[0], p0[1]);
        ctx.lineTo(xEnd, yEnd);
        ctx.strokeStyle = strokeCol;
        ctx.globalAlpha = st.pen_state === 'ligature' ? 0.35 : 0.92;
        ctx.lineWidth = Math.max(1.0, st.base_width_px * (0.45 + 0.7 * pressure));
        ctx.stroke();
        lastDrawn = [xEnd, yEnd];
        penTip = lastDrawn;
        if (p1[3] > currentTimeMs) break;
      }
      ctx.globalAlpha = 1.0;

      // Green pen-down start dot when colorByOrder is active
      if (colorByOrder && st.pen_state === 'down') {
        ctx.fillStyle = '#16a34a';
        ctx.beginPath();
        ctx.arc(pts[0][0], pts[0][1], 3.0, 0, Math.PI * 2);
        ctx.fill();
      }
      prevEnd = lastDrawn;
    }

    // Active glowing pen-tip indicator during playback
    if (penTip && currentTimeMs < totalDuration) {
      ctx.save();
      ctx.fillStyle = 'rgba(239, 68, 68, 0.25)';
      ctx.beginPath();
      ctx.arc(penTip[0], penTip[1], 11, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#ef4444';
      ctx.beginPath();
      ctx.arc(penTip[0], penTip[1], 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }, [trajectories, currentTimeMs, colorByOrder, showTravelLines, bgLoadedTick, totalDuration]);

  // Active stroke metadata for live HUD
  let activeStrokeIdx = 0;
  let activeChar = '';
  for (const st of trajectories.strokes || []) {
    if (st.start_time_ms <= currentTimeMs) {
      activeStrokeIdx = st.stroke_index + 1;
      if (st.char) activeChar = st.char;
    } else {
      break;
    }
  }

  return (
    <div className="trajectory-player">
      <div className="canvas-frame">
        <canvas ref={canvasRef} className="stage-canvas" />
      </div>
      <div className="playback-bar">
        <button
          className="btn-icon"
          onClick={() => {
            if (currentTimeMs >= totalDuration) setCurrentTimeMs(0);
            setPlaying((p) => !p);
          }}
          title={playing ? '暂停' : '播放书写轨迹'}
        >
          {playing ? <Pause size={16} /> : <Play size={16} />}
        </button>
        <button
          className="btn-icon"
          onClick={() => {
            setCurrentTimeMs(0);
            setPlaying(true);
          }}
          title="重播"
        >
          <RotateCcw size={15} />
        </button>
        <input
          type="range"
          min={0}
          max={totalDuration}
          step={10}
          value={Math.min(currentTimeMs, totalDuration)}
          onChange={(e) => {
            setPlaying(false);
            setCurrentTimeMs(Number(e.target.value));
          }}
          className="timeline-slider"
        />
        <span className="playback-meta">
          笔 {activeStrokeIdx}/{trajectories.total_strokes}
          {activeChar ? ` · 「${activeChar}」` : ''} · {(currentTimeMs / 1000).toFixed(1)}s / {(totalDuration / 1000).toFixed(1)}s
        </span>
        <select
          className="speed-select"
          value={speed}
          onChange={(e) => setSpeed(Number(e.target.value))}
        >
          <option value={0.5}>0.5x</option>
          <option value={1}>1x</option>
          <option value={2.5}>2.5x</option>
          <option value={5}>5x</option>
        </select>
      </div>
    </div>
  );
};
