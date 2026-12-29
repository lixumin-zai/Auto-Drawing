import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  Bot,
  CheckCircle2,
  Download,
  Eye,
  FileJson,
  Image as ImageIcon,
  Layers,
  PenTool,
  Play,
  Plus,
  RefreshCw,
  ScanSearch,
  Sparkles,
  Trash2,
  Type,
  Upload,
  AlertTriangle,
} from 'lucide-react';
import { api } from './api/client';
import { SplitCompareView } from './components/SplitCompareView';
import { TrajectoryPlayerCanvas } from './components/TrajectoryPlayerCanvas';
import type {
  DrawDocument,
  DrawLayer,
  DrawMode,
  HealthResponse,
  LayoutComplexity,
  PhotoLook,
  PresetsResponse,
  RenderResponse,
  StreamEvent,
  ViewMode,
} from './types/draw';

const MODE_META: Array<{ id: DrawMode; title: string; demo: 'exam_answer_and_grade' | 'text_formula_note' | 'query_synth_dataset' }> = [
  { id: 'image-annotate', title: '图生图作答/批注', demo: 'exam_answer_and_grade' },
  { id: 'text-to-handwriting', title: '纯文本/公式手写', demo: 'text_formula_note' },
  { id: 'query-synth', title: 'Query 数据合成', demo: 'query_synth_dataset' },
];

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [presets, setPresets] = useState<PresetsResponse | null>(null);
  const [mode, setMode] = useState<DrawMode>('image-annotate');
  const [complexity, setComplexity] = useState<LayoutComplexity>('rich');
  const [doc, setDoc] = useState<DrawDocument | null>(null);
  const [baseImage, setBaseImage] = useState<string | null>(null);
  const [renderRes, setRenderRes] = useState<RenderResponse | null>(null);
  const [selectedLayerId, setSelectedLayerId] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<ViewMode>('composite');
  const [colorByOrder, setColorByOrder] = useState(true);
  const [showTravelLines, setShowTravelLines] = useState(true);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [syncGlobalFont, setSyncGlobalFont] = useState(true);
  const renderAbortRef = useRef<AbortController | null>(null);
  const renderSeqRef = useRef(0);

  // Agent harness controls
  const [agentPrompt, setAgentPrompt] = useState('在试卷空白填空处填写真实手写答案，并在几何图上画辅助虚线，最后用红笔打勾批改');
  const [agentRunning, setAgentRunning] = useState(false);
  const [agentLogs, setAgentLogs] = useState<StreamEvent[]>([]);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    Promise.all([api.health(), api.presets()])
      .then(([h, p]) => {
        setHealth(h);
        setPresets(p);
      })
      .catch((e) => setErrorMsg(`无法连接后端 (8175): ${e.message}`));
    loadDemoForMode('exam_answer_and_grade', 'rich');
  }, []);

  const loadDemoForMode = async (
    demoId: 'exam_answer_and_grade' | 'text_formula_note' | 'query_synth_dataset',
    comp: LayoutComplexity = complexity,
  ) => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await api.loadDemo(demoId, comp);
      setDoc(res.document);
      setMode(res.document.mode);
      setBaseImage(res.document.mode === 'text-to-handwriting' ? null : (res.base_image || null));
      setRenderRes(res);
      setSelectedLayerId(res.document.layers[0]?.layer_id || null);
      setAgentPrompt(res.document.instruction || '');
    } catch (e) {
      setErrorMsg(String(e));
    } finally {
      setBusy(false);
    }
  };

  const reRender = async (nextDoc: DrawDocument, nextBase: string | null = baseImage) => {
    setDoc(nextDoc);
    renderAbortRef.current?.abort();
    const ac = new AbortController();
    renderAbortRef.current = ac;
    const seq = ++renderSeqRef.current;
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await api.renderDocument(
        nextDoc,
        nextDoc.mode === 'text-to-handwriting' ? null : nextBase,
        ac.signal,
      );
      if (seq === renderSeqRef.current) {
        setRenderRes(res);
      }
    } catch (e) {
      if ((e as Error).name !== 'AbortError' && seq === renderSeqRef.current) {
        setErrorMsg(String(e));
      }
    } finally {
      if (seq === renderSeqRef.current) {
        setBusy(false);
      }
    }
  };

  const handleModeSwitch = (m: DrawMode) => {
    setMode(m);
    const meta = MODE_META.find((x) => x.id === m);
    if (meta) loadDemoForMode(meta.demo, complexity);
  };

  const handleComplexitySwitch = (nextComp: LayoutComplexity) => {
    setComplexity(nextComp);
    const meta = MODE_META.find((x) => x.id === mode);
    if (meta) {
      loadDemoForMode(meta.demo, nextComp);
    } else if (doc) {
      const messyMap: Record<LayoutComplexity, number> = { simple: 0.45, standard: 1.15, rich: 1.45 };
      reRender({
        ...doc,
        writer_overrides: { ...doc.writer_overrides, layout_messiness: messyMap[nextComp] },
      });
    }
  };

  const handleUploadBaseImage = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !doc) return;
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = String(reader.result || '');
      setBaseImage(dataUrl);
      const nextDoc: DrawDocument = {
        ...doc,
        mode: mode === 'text-to-handwriting' ? 'image-annotate' : mode,
        title: file.name,
        layers: [],
      };
      if (mode === 'text-to-handwriting') setMode('image-annotate');
      setSelectedLayerId(null);
      reRender(nextDoc, dataUrl);
    };
    reader.readAsDataURL(file);
  };

  const selectedLayer = doc?.layers.find((l) => l.layer_id === selectedLayerId) || null;

  const updateSelectedLayer = (patch: Partial<DrawLayer>) => {
    if (!doc || !selectedLayer) return;
    const nextLayers = doc.layers.map((l) => (l.layer_id === selectedLayer.layer_id ? { ...l, ...patch } : l));
    reRender({ ...doc, layers: nextLayers });
  };

  const addLayer = (kind: DrawLayer['kind'], primitive = 'checkmark') => {
    if (!doc) return;
    const idx = doc.layers.length + 1;
    const lid = `${kind}_${idx}`;
    const newLayer: DrawLayer = {
      layer_id: lid,
      kind,
      label: kind === 'text' ? `手写文本 ${idx}` : kind === 'svg' ? `SVG图形 ${idx}` : `${primitive} ${idx}`,
      semantic_role: kind === 'primitive' ? 'grading_mark' : 'handwritten_answer',
      bind_target: null,
      query_refs: [],
      bbox_norm: kind === 'text' ? [150, 180 + (idx % 5) * 90, 680, 260 + (idx % 5) * 90] : [650, 200, 820, 320],
      anchor_norm: null,
      points_norm: [],
      text: kind === 'text' ? '解：x = \\frac{1}{2} + \\sqrt{3}' : '',
      svg:
        kind === 'svg'
          ? '<svg viewBox="0 0 220 120"><rect x="12" y="20" width="90" height="70"/><line x1="108" y1="55" x2="150" y2="55"/><circle cx="182" cy="55" r="28"/></svg>'
          : '',
      primitive: kind === 'primitive' ? primitive : '',
      primitive_params: {},
      freehand_strokes_norm: [],
      font_size_px: 34,
      line_spacing: 1.5,
      align: 'left',
      auto_fit: true,
      wrap: true,
      pen_preset: kind === 'primitive' ? 'gel_red' : 'gel_blue',
      color_override: null,
      width_override_px: null,
      writer_profile: kind === 'primitive' ? 'teacher_red' : null,
      jitter_scale: 1.0,
      ligature_override: null,
      rotation_deg: 0,
      perspective_quad_norm: null,
      allow_overlap_printed: kind !== 'text',
      seed_offset: idx * 7,
    };
    const nextDoc = { ...doc, layers: [...doc.layers, newLayer] };
    setSelectedLayerId(lid);
    reRender(nextDoc);
  };

  const deleteLayer = (lid: string) => {
    if (!doc) return;
    const nextLayers = doc.layers.filter((l) => l.layer_id !== lid);
    if (selectedLayerId === lid) setSelectedLayerId(nextLayers[0]?.layer_id || null);
    reRender({ ...doc, layers: nextLayers });
  };

  const handleAnalyzeZones = async () => {
    if (!baseImage || !doc) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const info = await api.analyzeZones(baseImage);
      setAgentLogs((prev) => [
        ...prev,
        { type: 'tool_end', name: 'detect_writing_zones', ok: true, result_summary: `检测到 ${info.zone_count} 个候选填空/空白书写区` },
      ]);
    } catch (e) {
      setErrorMsg(String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleRunAgent = async () => {
    if (!agentPrompt.trim()) return;
    if (agentRunning) {
      abortRef.current?.abort();
      setAgentRunning(false);
      return;
    }
    const ac = new AbortController();
    abortRef.current = ac;
    setAgentRunning(true);
    setAgentLogs([]);
    setErrorMsg(null);
    try {
      await api.streamHarness(
        {
          instruction: agentPrompt,
          mode,
          base_image: mode === 'text-to-handwriting' ? null : baseImage,
          document: doc,
          max_turns: 10,
          max_cost_cny: 1.0,
        },
        (ev) => {
          setAgentLogs((prev) => [...prev.slice(-40), ev]);
          if (ev.type === 'error' && ev.message) {
            setErrorMsg(ev.message);
          }
          if (ev.type === 'result' && ev.result) {
            const r = ev.result as unknown as RenderResponse;
            if (r.document) {
              setDoc(r.document);
              setRenderRes(r);
              setSelectedLayerId(r.document.layers[0]?.layer_id || null);
            }
          }
        },
        ac.signal,
      );
    } catch (e) {
      if ((e as Error).name !== 'AbortError') setErrorMsg(String(e));
    } finally {
      setAgentRunning(false);
    }
  };

  const handleExportZip = async () => {
    if (!doc) return;
    setBusy(true);
    try {
      const blob = await api.exportZip(doc, doc.mode === 'text-to-handwriting' ? null : baseImage);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${doc.document_id}-autodraw.zip`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (e) {
      setErrorMsg(String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleDownloadTrajectories = () => {
    if (!renderRes) return;
    const blob = new Blob([JSON.stringify(renderRes.trajectories, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${renderRes.document.document_id}-trajectories.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="app-shell">
      {/* Top Bar */}
      <header className="topbar">
        <div className="brand">
          <PenTool size={20} className="brand-icon" />
          <span className="brand-name">Auto-Draw Studio</span>
          {health && (
            <span className="pill-badge">
              {health.stroke_library.neural_hand_count
                ? `${health.stroke_library.neural_hand_count} 套神经网络真实手写 · ${health.stroke_library.mathwriting_symbol_count || 0} 真实符号 · ${health.stroke_library.hanzi_count.toLocaleString()} 汉字兜底`
                : `${health.stroke_library.hanzi_count.toLocaleString()} 汉字笔顺 · ${health.stroke_library.hershey_fonts.length} 英数单线体`}
            </span>
          )}
        </div>

        <nav className="mode-tabs">
          {MODE_META.map((m) => (
            <button
              key={m.id}
              className={`mode-tab ${mode === m.id ? 'active' : ''}`}
              onClick={() => handleModeSwitch(m.id)}
            >
              {m.title}
            </button>
          ))}
        </nav>

        <div className="topbar-actions">
          <button className="btn-secondary" onClick={handleDownloadTrajectories} disabled={!renderRes}>
            <FileJson size={15} />
            导出轨迹 JSON
          </button>
          <button className="btn-primary" onClick={handleExportZip} disabled={!doc || busy}>
            <Download size={15} />
            导出完整 ZIP
          </button>
        </div>
      </header>

      {errorMsg && (
        <div className="error-banner">
          <AlertTriangle size={15} />
          <span>{errorMsg}</span>
          <button onClick={() => setErrorMsg(null)}>×</button>
        </div>
      )}

      {/* Main 3-Column Studio */}
      <div className="studio-grid">
        {/* LEFT SIDEBAR: Task, Agent & Layers */}
        <aside className="panel panel-left">
          <section className="card">
            <div className="card-title">
              <Bot size={15} />
              <span>自动手写 Agent 闭环</span>
              <span className={`dot-status ${health?.vlm_configured ? 'ok' : 'warn'}`}>
                {health?.vlm_configured ? 'VLM 已配置' : '可离线演示 / 配密钥启用 VLM'}
              </span>
            </div>
            <textarea
              className="prompt-box"
              rows={3}
              value={agentPrompt}
              onChange={(e) => setAgentPrompt(e.target.value)}
              placeholder="输入作答任务、文本内容或目标 Query 规格..."
            />
            <div className="btn-row">
              <button className="btn-primary flex-1" onClick={handleRunAgent}>
                <Sparkles size={14} />
                {agentRunning ? '停止 Agent' : '运行闭环 Agent'}
              </button>
              {baseImage && (
                <button className="btn-secondary" onClick={handleAnalyzeZones} title="检测底图空白/下划线书写区">
                  <ScanSearch size={14} />
                  测空位
                </button>
              )}
            </div>
            {agentLogs.length > 0 && (
              <div className="agent-log">
                {agentLogs.map((ev, i) => (
                  <div key={i} className="log-line">
                    <span className="log-tag">{ev.name || ev.type}</span>
                    <span>{ev.result_summary || ev.message || (ev.turn ? `Turn ${ev.turn}` : '')}</span>
                  </div>
                ))}
              </div>
            )}
          </section>

          <section className="card">
            <div className="card-title">
              <ImageIcon size={15} />
              <span>底图与纸张</span>
            </div>
            {mode !== 'text-to-handwriting' ? (
              <div className="btn-row">
                <label className="btn-secondary flex-1 upload-label">
                  <Upload size={14} />
                  上传底图
                  <input type="file" accept="image/*" hidden onChange={handleUploadBaseImage} />
                </label>
                <button
                  className="btn-secondary"
                  onClick={() => loadDemoForMode(mode === 'query-synth' ? 'query_synth_dataset' : 'exam_answer_and_grade')}
                >
                  内置示例
                </button>
              </div>
            ) : (
              <div className="field-group">
                <label>纸张底纹</label>
                <select
                  value={doc?.paper_preset || 'lined_paper'}
                  onChange={(e) => doc && reRender({ ...doc, paper_preset: e.target.value })}
                >
                  {Object.entries(presets?.paper_presets || {}).map(([k, v]) => (
                    <option key={k} value={k}>
                      {v.name}
                    </option>
                  ))}
                </select>
              </div>
            )}
          </section>

          <section className="card flex-1-scroll">
            <div className="card-title">
              <Layers size={15} />
              <span>手写图层 ({doc?.layers.length || 0})</span>
            </div>
            <div className="add-layer-row">
              <button className="btn-chip" onClick={() => addLayer('text')}>
                <Type size={13} /> +文本/公式
              </button>
              <button className="btn-chip" onClick={() => addLayer('primitive', 'checkmark')}>
                <Plus size={13} /> +批注原语
              </button>
              <button className="btn-chip" onClick={() => addLayer('svg')}>
                <Plus size={13} /> +SVG图形
              </button>
            </div>
            <div className="layer-list">
              {(doc?.layers || []).map((l) => (
                <div
                  key={l.layer_id}
                  className={`layer-item ${selectedLayerId === l.layer_id ? 'selected' : ''}`}
                  onClick={() => setSelectedLayerId(l.layer_id)}
                >
                  <div className="layer-item-main">
                    <span className={`kind-pill kind-${l.kind}`}>{l.kind}</span>
                    <span className="layer-label">{l.label || l.layer_id}</span>
                  </div>
                  <button
                    className="btn-ghost-del"
                    onClick={(e) => {
                      e.stopPropagation();
                      deleteLayer(l.layer_id);
                    }}
                    title="删除图层"
                  >
                    <Trash2 size={13} />
                  </button>
                </div>
              ))}
            </div>
          </section>
        </aside>

        {/* CENTER STAGE: Composite / Split / Mask / Live Trajectory Player */}
        <main className="stage">
          <div className="stage-toolbar">
            <div className="view-pills">
              {(
                [
                  ['composite', '合成效果图'],
                  ['split', '拉帘对比'],
                  ['mask', 'Mask 掩码'],
                  ['trajectory', '书写轨迹回放'],
                  ['base', '底图 / 纸张'],
                ] as Array<[ViewMode, string]>
              ).map(([vid, vlabel]) => (
                <button
                  key={vid}
                  className={`view-pill ${viewMode === vid ? 'active' : ''}`}
                  onClick={() => setViewMode(vid)}
                >
                  {vid === 'trajectory' ? <Play size={13} /> : <Eye size={13} />}
                  {vlabel}
                </button>
              ))}
            </div>
            {viewMode === 'trajectory' && (
              <div className="traj-toggles">
                <label className="check-inline">
                  <input type="checkbox" checked={colorByOrder} onChange={(e) => setColorByOrder(e.target.checked)} />
                  按笔顺着色 (蓝→红)
                </label>
                <label className="check-inline">
                  <input type="checkbox" checked={showTravelLines} onChange={(e) => setShowTravelLines(e.target.checked)} />
                  显示抬笔空移线
                </label>
              </div>
            )}
            <button className="btn-secondary" onClick={() => doc && reRender(doc)} disabled={!doc || busy}>
              <RefreshCw size={14} className={busy ? 'spin' : ''} />
              重渲
            </button>
          </div>

          <div className="stage-viewport">
            {busy && (
              <div className="render-loading-pill">
                <RefreshCw size={13} className="spin" />
                正在重渲笔迹与轨迹...
              </div>
            )}
            {!renderRes ? (
              <div className="empty-stage">正在加载手写引擎与示例场景...</div>
            ) : viewMode === 'composite' ? (
              <img src={renderRes.composite_image} alt="composite" className="stage-img" />
            ) : viewMode === 'base' ? (
              <img src={renderRes.base_image || renderRes.composite_image} alt="base" className="stage-img" />
            ) : viewMode === 'mask' ? (
              <div className="mask-dual">
                <div className="mask-pane">
                  <span className="pane-badge">Mask + 多边形叠加图</span>
                  <img src={renderRes.mask_overlay_image} alt="mask overlay" className="stage-img" />
                </div>
                <div className="mask-pane">
                  <span className="pane-badge">二值手写掩码 (all_handwriting.png)</span>
                  <img src={renderRes.all_mask_image} alt="binary mask" className="stage-img mask-dark" />
                </div>
              </div>
            ) : viewMode === 'split' ? (
              <SplitCompareView
                beforeSrc={renderRes.base_image || renderRes.composite_image}
                afterSrc={renderRes.composite_image}
              />
            ) : (
              <TrajectoryPlayerCanvas
                baseImageSrc={renderRes.base_image}
                trajectories={renderRes.trajectories}
                colorByOrder={colorByOrder}
                showTravelLines={showTravelLines}
              />
            )}
          </div>
        </main>

        {/* RIGHT INSPECTOR: Layer Controls, Writer Profile, Trajectory & Audit Stats */}
        <aside className="panel panel-right">
          {/* Trajectory & Audit Summary */}
          {renderRes && (
            <section className="card">
              <div className="card-title">
                <Activity size={15} />
                <span>轨迹与审计统计</span>
                <span className={`audit-pill ${renderRes.audit.passed ? 'pass' : 'fail'}`}>
                  <CheckCircle2 size={13} />
                  {renderRes.audit.passed ? '审计通过' : `${renderRes.audit.error_count} 错误`}
                </span>
              </div>
              <div className="stats-grid">
                <div className="stat-cell">
                  <div className="stat-val">{renderRes.trajectories.total_strokes}</div>
                  <div className="stat-lbl">总笔画数</div>
                </div>
                <div className="stat-cell">
                  <div className="stat-val">{renderRes.trajectories.total_points.toLocaleString()}</div>
                  <div className="stat-lbl">轨迹采样点</div>
                </div>
                <div className="stat-cell">
                  <div className="stat-val">{(renderRes.trajectories.total_duration_ms / 1000).toFixed(1)}s</div>
                  <div className="stat-lbl">模拟书写时长</div>
                </div>
                <div className="stat-cell">
                  <div className="stat-val">{(renderRes.audit.total_ink_coverage * 100).toFixed(2)}%</div>
                  <div className="stat-lbl">墨迹覆盖率</div>
                </div>
              </div>
              {renderRes.audit.issues.length > 0 && (
                <div className="audit-issues">
                  {renderRes.audit.issues.map((iss, idx) => (
                    <div key={idx} className={`issue-item sev-${iss.severity}`}>
                      [{iss.code}] {iss.message}
                    </div>
                  ))}
                </div>
              )}
            </section>
          )}

          {/* Global Writer Profile & Layout Complexity */}
          {doc && (
            <section className="card">
              <div className="card-title">
                <PenTool size={15} />
                <span>版面复杂度与写字风格</span>
              </div>

              <div className="field-group">
                <label>版面复杂度档位</label>
                <div className="segmented-3">
                  {(
                    [
                      ['simple', '简洁'],
                      ['standard', '标准'],
                      ['rich', '复杂(涂改/侧注)'],
                    ] as Array<[LayoutComplexity, string]>
                  ).map(([cid, clbl]) => (
                    <button
                      key={cid}
                      className={`seg-btn ${complexity === cid ? 'active' : ''}`}
                      onClick={() => handleComplexitySwitch(cid)}
                    >
                      {clbl}
                    </button>
                  ))}
                </div>
              </div>

              <div className="field-group">
                <label>
                  版面随性度 / 凌乱度 ({Number(doc.writer_overrides.layout_messiness ?? 1.15).toFixed(2)})
                </label>
                <input
                  type="range"
                  min={0}
                  max={2}
                  step={0.05}
                  value={Number(doc.writer_overrides.layout_messiness ?? 1.15)}
                  onChange={(e) =>
                    reRender({
                      ...doc,
                      writer_overrides: { ...doc.writer_overrides, layout_messiness: Number(e.target.value) },
                    })
                  }
                />
              </div>

              <div className="field-row">
                <div className="field-group flex-1">
                  <label>写字人人设 / 字体 (15套真实手写)</label>
                  <select
                    value={doc.writer_profile}
                    onChange={(e) => {
                      const nextProfile = e.target.value;
                      const nextLayers = syncGlobalFont
                        ? doc.layers.map((l) => (l.kind === 'text' ? { ...l, writer_profile: null } : l))
                        : doc.layers;
                      reRender({ ...doc, writer_profile: nextProfile, layers: nextLayers });
                    }}
                  >
                    {Object.entries(presets?.writer_profiles || {}).map(([k, v]) => (
                      <option key={k} value={k}>
                        {v.name}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="field-group" style={{ width: '96px' }}>
                  <label>光影质感</label>
                  <select
                    value={doc.compositor_config.photo_look || 'clean'}
                    onChange={(e) =>
                      reRender({
                        ...doc,
                        compositor_config: {
                          ...doc.compositor_config,
                          photo_look: e.target.value as PhotoLook,
                        },
                      })
                    }
                  >
                    <option value="clean">清晰原图</option>
                    <option value="photo">实拍光影</option>
                    <option value="scan">扫描件</option>
                  </select>
                </div>
              </div>
              <label className="check-inline" style={{ fontSize: '11px', color: 'var(--muted)' }}>
                <input
                  type="checkbox"
                  checked={syncGlobalFont}
                  onChange={(e) => setSyncGlobalFont(e.target.checked)}
                />
                切换全局字体时同步覆盖全部文字图层
              </label>

              <div className="field-row">
                <div className="field-group flex-1">
                  <label>随机种子 (Seed)</label>
                  <input
                    type="number"
                    value={doc.seed}
                    onChange={(e) => reRender({ ...doc, seed: Number(e.target.value) || 0 })}
                  />
                </div>
                <div className="field-group flex-1">
                  <label>额外倾斜 ({Number(doc.writer_overrides.slant_deg ?? 2)}°)</label>
                  <input
                    type="range"
                    min={-10}
                    max={18}
                    step={1}
                    value={Number(doc.writer_overrides.slant_deg ?? 2)}
                    onChange={(e) =>
                      reRender({
                        ...doc,
                        writer_overrides: { ...doc.writer_overrides, slant_deg: Number(e.target.value) },
                      })
                    }
                  />
                </div>
              </div>
              <div className="field-group">
                <label>笔画抖动 ({Number(doc.writer_overrides.stroke_jitter ?? 0.30).toFixed(2)})</label>
                <input
                  type="range"
                  min={0}
                  max={1.2}
                  step={0.05}
                  value={Number(doc.writer_overrides.stroke_jitter ?? 0.30)}
                  onChange={(e) =>
                    reRender({
                      ...doc,
                      writer_overrides: { ...doc.writer_overrides, stroke_jitter: Number(e.target.value) },
                    })
                  }
                />
              </div>
            </section>
          )}

          {/* Selected Layer Inspector */}
          {selectedLayer && (
            <section className="card flex-1-scroll">
              <div className="card-title">
                <span>图层编辑 · {selectedLayer.layer_id}</span>
              </div>

              <div className="field-row">
                <div className="field-group flex-1">
                  <label>笔刷材质</label>
                  <select
                    value={selectedLayer.pen_preset}
                    onChange={(e) => updateSelectedLayer({ pen_preset: e.target.value })}
                  >
                    {Object.entries(presets?.pen_presets || {}).map(([k, v]) => (
                      <option key={k} value={k}>
                        {v.name}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="field-group flex-1">
                  <label>单层手写体</label>
                  <select
                    value={selectedLayer.writer_profile || ''}
                    onChange={(e) => updateSelectedLayer({ writer_profile: e.target.value || null })}
                  >
                    <option value="">跟随全局</option>
                    {Object.entries(presets?.writer_profiles || {}).map(([k, v]) => (
                      <option key={k} value={k}>
                        {v.name}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              {selectedLayer.kind === 'text' && (
                <>
                  <div className="field-group">
                    <label>手写文本 / 轻量化公式 (支持 ^ _ \frac \sqrt)</label>
                    <textarea
                      rows={4}
                      value={selectedLayer.text}
                      onChange={(e) => updateSelectedLayer({ text: e.target.value })}
                    />
                  </div>
                  <div className="field-row">
                    <div className="field-group flex-1">
                      <label>字号 ({selectedLayer.font_size_px || 32} px)</label>
                      <input
                        type="range"
                        min={14}
                        max={96}
                        step={2}
                        value={selectedLayer.font_size_px || 32}
                        onChange={(e) =>
                          updateSelectedLayer({
                            font_size_px: Number(e.target.value) || 32,
                            auto_fit: false,
                          })
                        }
                      />
                    </div>
                    <div className="field-group" style={{ width: '74px' }}>
                      <label>数值</label>
                      <input
                        type="number"
                        min={12}
                        max={140}
                        value={selectedLayer.font_size_px || 32}
                        onChange={(e) =>
                          updateSelectedLayer({
                            font_size_px: Number(e.target.value) || 32,
                            auto_fit: false,
                          })
                        }
                      />
                    </div>
                  </div>
                  <div className="field-row" style={{ alignItems: 'center' }}>
                    <label className="check-inline flex-1" style={{ fontSize: '11px', color: 'var(--muted)' }}>
                      <input
                        type="checkbox"
                        checked={selectedLayer.auto_fit}
                        onChange={(e) => updateSelectedLayer({ auto_fit: e.target.checked })}
                      />
                      自动缩放适配框内 (auto_fit)
                    </label>
                    <div className="field-group flex-1">
                      <label>旋转 ({selectedLayer.rotation_deg}°)</label>
                      <input
                        type="range"
                        min={-25}
                        max={25}
                        step={0.5}
                        value={selectedLayer.rotation_deg}
                        onChange={(e) => updateSelectedLayer({ rotation_deg: Number(e.target.value) })}
                      />
                    </div>
                  </div>
                </>
              )}

              {selectedLayer.kind === 'primitive' && (
                <div className="field-group">
                  <label>原语类型</label>
                  <select
                    value={selectedLayer.primitive}
                    onChange={(e) => updateSelectedLayer({ primitive: e.target.value })}
                  >
                    {Object.entries(presets?.primitives || {}).map(([k, desc]) => (
                      <option key={k} value={k}>
                        {k} · {desc}
                      </option>
                    ))}
                  </select>
                </div>
              )}

              {selectedLayer.kind === 'svg' && (
                <div className="field-group">
                  <label>SVG 轮廓代码</label>
                  <textarea
                    rows={5}
                    className="mono"
                    value={selectedLayer.svg}
                    onChange={(e) => updateSelectedLayer({ svg: e.target.value })}
                  />
                </div>
              )}

              {selectedLayer.bbox_norm && selectedLayer.bbox_norm.length === 4 && (
                <div className="field-group">
                  <label>区域位置 (0–1000: xmin, ymin, xmax, ymax)</label>
                  <div className="bbox-grid">
                    {['xmin', 'ymin', 'xmax', 'ymax'].map((lbl, idx) => (
                      <input
                        key={lbl}
                        type="number"
                        value={Math.round(selectedLayer.bbox_norm![idx])}
                        onChange={(e) => {
                          const next = [...selectedLayer.bbox_norm!];
                          next[idx] = Number(e.target.value);
                          updateSelectedLayer({ bbox_norm: next });
                        }}
                        title={lbl}
                      />
                    ))}
                  </div>
                </div>
              )}

              <div className="field-group">
                <label>图层抖动倍率 ({selectedLayer.jitter_scale.toFixed(2)}x)</label>
                <input
                  type="range"
                  min={0}
                  max={2}
                  step={0.1}
                  value={selectedLayer.jitter_scale}
                  onChange={(e) => updateSelectedLayer({ jitter_scale: Number(e.target.value) })}
                />
              </div>
            </section>
          )}

          {/* Mode C Query List */}
          {doc && doc.queries.length > 0 && (
            <section className="card">
              <div className="card-title">
                <span>目标 Query 绑定 ({doc.queries.length})</span>
              </div>
              <div className="query-list">
                {doc.queries.map((q) => (
                  <div key={q.query_id} className="query-item">
                    <span className="kind-pill kind-query">{q.query_type}</span>
                    <span className="query-text">{q.query}</span>
                    <span className="query-targets">
                      → {q.target_layer_ids.length ? q.target_layer_ids.join(', ') : '[] (拒识)'}
                    </span>
                  </div>
                ))}
              </div>
            </section>
          )}
        </aside>
      </div>
    </div>
  );
}
