import React, { useState } from 'react';

interface Props {
  beforeSrc: string;
  afterSrc: string;
  beforeLabel?: string;
  afterLabel?: string;
}

export const SplitCompareView: React.FC<Props> = ({
  beforeSrc,
  afterSrc,
  beforeLabel = '原图 / 底纸',
  afterLabel = '合成手写图',
}) => {
  const [splitPct, setSplitPct] = useState(50);

  return (
    <div className="split-compare-wrap">
      <div className="split-stage">
        <img src={afterSrc} alt="composite" className="split-img" />
        <div className="split-overlay" style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}>
          <img src={beforeSrc} alt="base" className="split-img" />
        </div>
        <div className="split-divider" style={{ left: `${splitPct}%` }}>
          <span className="split-knob">⇆</span>
        </div>
        <span className="split-tag split-tag-left">{beforeLabel}</span>
        <span className="split-tag split-tag-right">{afterLabel}</span>
      </div>
      <div className="split-slider-row">
        <span>拉帘对比 ({splitPct}%)</span>
        <input
          type="range"
          min={0}
          max={100}
          value={splitPct}
          onChange={(e) => setSplitPct(Number(e.target.value))}
          className="timeline-slider"
        />
      </div>
    </div>
  );
};
