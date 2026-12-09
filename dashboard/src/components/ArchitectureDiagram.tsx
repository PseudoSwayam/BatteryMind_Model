import { useMemo, useState } from 'react';
import { Minus, Plus, RotateCcw } from 'lucide-react';
import type { ArchitectureSpec } from '../types/project';

interface Props {
  spec: ArchitectureSpec;
  title: string;
  interactive?: boolean;
}

const tones: Record<string, { fill: string; stroke: string }> = {
  input: { fill: '#f1e6d5', stroke: '#ddc7a6' },
  conv: { fill: '#eee4d7', stroke: '#d9c9b3' },
  sequence: { fill: '#f1e8df', stroke: '#decec0' },
  head: { fill: '#eee9dc', stroke: '#d9ccb1' },
  output: { fill: '#f5ebd9', stroke: '#e4d0ab' },
  neutral: { fill: '#f2ece3', stroke: '#ded4c6' },
};

export function ArchitectureDiagram({ spec, title, interactive = true }: Props) {
  const [selectedId, setSelectedId] = useState(spec.nodes[0]?.id ?? '');
  const [scale, setScale] = useState(1);
  const selected = useMemo(() => spec.nodes.find((item) => item.id === selectedId) ?? spec.nodes[0], [selectedId, spec.nodes]);
  const byId = new Map(spec.nodes.map((item) => [item.id, item]));

  return (
    <div className="architecture-wrap">
      <div className="diagram-toolbar">
        <div><span className="eyebrow">Architecture map</span><h3>{title}</h3></div>
        <div className="diagram-controls" aria-label="Diagram zoom controls">
          <button type="button" aria-label="Zoom out" onClick={() => setScale((value) => Math.max(0.72, value - 0.12))}><Minus size={15} /></button>
          <span>{Math.round(scale * 100)}%</span>
          <button type="button" aria-label="Zoom in" onClick={() => setScale((value) => Math.min(1.35, value + 0.12))}><Plus size={15} /></button>
          <button type="button" aria-label="Reset zoom" onClick={() => setScale(1)}><RotateCcw size={14} /></button>
        </div>
      </div>
      <div className="architecture-canvas">
        <svg viewBox={`0 0 ${spec.width} ${spec.height}`} role="img" aria-label={`${title} architecture diagram`}>
          <defs>
            <marker id="arrow-head" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto">
              <path d="M0,0 L8,4 L0,8 z" fill="#9c8465" />
            </marker>
          </defs>
          <g transform={`translate(${(1 - scale) * spec.width / 2} ${(1 - scale) * spec.height / 2}) scale(${scale})`}>
            {spec.links.map((link, index) => {
              const from = byId.get(link.from);
              const to = byId.get(link.to);
              if (!from || !to) return null;
              const fx = from.x + from.w / 2;
              const fy = from.y + from.h / 2;
              const tx = to.x + to.w / 2;
              const ty = to.y + to.h / 2;
              const startX = fx + Math.sign(tx - fx || 1) * from.w * 0.44;
              const endX = tx - Math.sign(tx - fx || 1) * to.w * 0.44;
              const midX = (startX + endX) / 2;
              const path = Math.abs(ty - fy) < 8
                ? `M ${startX} ${fy} L ${endX} ${ty}`
                : `M ${startX} ${fy} C ${midX} ${fy}, ${midX} ${ty}, ${endX} ${ty}`;
              return <g key={`${link.from}-${link.to}-${index}`}>
                <path d={path} fill="none" stroke={link.dashed ? '#c7b69d' : '#9c8465'} strokeWidth="1.6" strokeDasharray={link.dashed ? '5 5' : undefined} markerEnd="url(#arrow-head)" />
                {link.label && <text x={midX} y={(fy + ty) / 2 - 9} textAnchor="middle" className="diagram-link-label">{link.label}</text>}
              </g>;
            })}
            {spec.nodes.map((item) => {
              const active = selected?.id === item.id;
              return <g key={item.id} role={interactive ? 'button' : undefined} tabIndex={interactive ? 0 : undefined}
                aria-label={`${item.label}: ${item.detail}`} aria-pressed={interactive ? active : undefined}
                className={`diagram-node ${interactive ? 'clickable' : ''} ${active ? 'active' : ''}`}
                onClick={() => interactive && setSelectedId(item.id)}
                onKeyDown={(event) => { if (interactive && (event.key === 'Enter' || event.key === ' ')) { event.preventDefault(); setSelectedId(item.id); } }}>
                <rect x={item.x} y={item.y} width={item.w} height={item.h} rx="12" fill={tones[item.tone ?? 'neutral'].fill} stroke={active ? '#98764f' : tones[item.tone ?? 'neutral'].stroke} strokeWidth={active ? 2 : 1} />
                <text x={item.x + 13} y={item.y + 25} className="diagram-node-title">{item.label}</text>
                <text x={item.x + 13} y={item.y + 48} className="diagram-node-sub">{item.sub}</text>
              </g>;
            })}
          </g>
        </svg>
      </div>
      {interactive && selected && <div className="node-inspector">
        <span className="inspector-dot" />
        <div><span className="eyebrow">Selected component</span><strong>{selected.label}</strong><p>{selected.detail}</p></div>
        <code>{selected.sub}</code>
      </div>}
    </div>
  );
}
