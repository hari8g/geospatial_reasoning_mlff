import { useState, useEffect, useCallback, useRef } from "react";

// ── Palette ──────────────────────────────────────────────────────────────────
const C = {
  bg:       "#04060d",
  surface:  "#080d1a",
  border:   "#0f1f3a",
  dim:      "#1a2d50",
  muted:    "#3a5070",
  text:     "#c8daf0",
  bright:   "#e8f4ff",
  green:    "#00e8a2",
  amber:    "#f5a623",
  red:      "#ff3d5a",
  blue:     "#2196f3",
  purple:   "#9c60ff",
  cyan:     "#00d4ff",
};

const STATUS = {
  AUTO_PROCESSED:   { color: C.green,  label: "AUTO",     badge: "bg" },
  SOFT_FLAG:        { color: C.amber,  label: "AUDIT",    badge: "amber" },
  REVIEW_REQUIRED:  { color: C.red,    label: "REVIEW",   badge: "red" },
  PENDING:          { color: C.muted,  label: "PENDING",  badge: "dim" },
};

const EXC = {
  CLASS_MISMATCH:      { icon: "⚡", label: "Class ⚡",    color: "#f5a623" },
  PLATE_PARTIAL:       { icon: "👁", label: "Plate 👁",    color: "#00d4ff" },
  NO_TRANSPONDER:      { icon: "📡", label: "No RFID",     color: "#9c60ff" },
  CONVOY:              { icon: "🚗", label: "Convoy 🚗",   color: "#ff6b35" },
  SENSOR_DISAGREEMENT: { icon: "⚖", label: "Sensor ⚖",   color: "#ff3d5a" },
  LIFT_AXLE:           { icon: "🔧", label: "Lift Axle",   color: "#f5a623" },
};

const CLASSES = { 1:"Moto", 2:"Car", 3:"LCV", 4:"Bus/2A", 5:"Truck3A", 6:"Truck4A", 7:"Multi-A" };
const PLATES  = ["MH12AB3456","DL01CD7890","KA03EF2345","TN22GH5678","GJ05IJ9012","RJ14KL3456","MH04TA4839","KA05XX1234"];

// ── Mock transaction generator ────────────────────────────────────────────────
function useLiveTransactions() {
  const [txns, setTxns] = useState([]);
  const [metrics, setMetrics] = useState({
    total:0, auto:0, flag:0, review:0, resolved:0, avgLatency:0
  });
  const counter = useRef(0);

  useEffect(() => {
    const interval = setInterval(() => {
      counter.current++;
      const hasExc = Math.random() < 0.22;
      const excType = hasExc ? Object.keys(EXC)[Math.floor(Math.random() * Object.keys(EXC).length)] : null;
      const cls = Math.random() < 0.65 ? 2 : [3,4,5][Math.floor(Math.random()*3)];
      const toll = {1:30,2:85,3:130,4:180,5:270,6:340,7:420}[cls];
      const conf = excType ? 0.52 + Math.random()*0.35 : 0.85 + Math.random()*0.14;
      const queries = excType ? Math.floor(Math.random()*3)+1 : 0;
      const rSpatial = queries > 0 && Math.random() < 0.05 ? -1 : 0;
      const status = excType
        ? conf >= 0.88 ? "AUTO_PROCESSED" : conf >= 0.72 ? "SOFT_FLAG" : "REVIEW_REQUIRED"
        : "AUTO_PROCESSED";
      const latency = 220 + Math.random()*380 + queries*150;
      const dppLogDet = -(3.5 + Math.random()*5);

      const tx = {
        id: `TX-${String(counter.current).padStart(6,"0")}`,
        gantry: "G001",
        lane: Math.ceil(Math.random()*4),
        ts: Date.now(),
        plate: Math.random()>0.08 ? PLATES[Math.floor(Math.random()*PLATES.length)] : null,
        cls, toll, conf,
        axles: cls<=2 ? 2 : cls===5 ? 3 : 4,
        status, excType,
        queries, rSpatial,
        stage1: 35+Math.random()*20,
        stage2: latency - 35,
        latency,
        dppLogDet,
        queryType: excType==="CLASS_MISMATCH" ? "class_verify" : "plate_read",
      };

      setTxns(prev => [tx, ...prev].slice(0, 300));
      setMetrics(prev => {
        const n = prev.total + 1;
        return {
          total: n,
          auto: prev.auto + (status==="AUTO_PROCESSED" ? 1 : 0),
          flag: prev.flag + (status==="SOFT_FLAG" ? 1 : 0),
          review: prev.review + (status==="REVIEW_REQUIRED" ? 1 : 0),
          resolved: prev.resolved + (excType && status==="AUTO_PROCESSED" ? 1 : 0),
          avgLatency: (prev.avgLatency*(n-1) + latency) / n,
        };
      });
    }, 700 + Math.random()*600);
    return () => clearInterval(interval);
  }, []);

  return { txns, metrics };
}

// ── Sub-components ────────────────────────────────────────────────────────────
function KVMetric({ label, value, sub, accent }) {
  return (
    <div style={{
      background: C.surface,
      border: `1px solid ${C.border}`,
      borderTop: `2px solid ${accent}`,
      borderRadius: 8, padding: "16px 20px",
      position: "relative", overflow: "hidden",
    }}>
      <div style={{
        position:"absolute", top:0, right:0, width:50, height:50,
        background:`radial-gradient(circle at top right, ${accent}22, transparent 70%)`,
      }}/>
      <div style={{ fontSize:10, color:C.muted, letterSpacing:"0.14em",
                    textTransform:"uppercase", fontFamily:"'Courier New',monospace", marginBottom:6 }}>
        {label}
      </div>
      <div style={{ fontSize:28, fontWeight:700, color:accent, lineHeight:1,
                    fontFamily:"'Courier New',monospace" }}>
        {value}
      </div>
      {sub && <div style={{ fontSize:10, color:C.muted, marginTop:5,
                             fontFamily:"'Courier New',monospace" }}>{sub}</div>}
    </div>
  );
}

function ConfBar({ v, w=18 }) {
  const n = Math.round(v * w);
  const col = v>=0.88 ? C.green : v>=0.72 ? C.amber : C.red;
  return (
    <span style={{ fontFamily:"'Courier New',monospace", fontSize:11, color:col }}>
      {"█".repeat(n)}{"░".repeat(w-n)} {(v*100).toFixed(0)}%
    </span>
  );
}

function StatusBadge({ status }) {
  const s = STATUS[status] || STATUS.PENDING;
  return (
    <span style={{
      background: `${s.color}18`,
      color: s.color,
      border: `1px solid ${s.color}44`,
      borderRadius: 3, padding: "2px 7px",
      fontSize: 9, letterSpacing: "0.12em",
      fontFamily: "'Courier New',monospace", fontWeight: 700,
    }}>{s.label}</span>
  );
}

function TxRow({ tx, idx }) {
  const [open, setOpen] = useState(false);
  const exc = tx.excType ? EXC[tx.excType] : null;
  const age = Math.floor((Date.now() - tx.ts) / 1000);

  return (
    <div
      onClick={() => setOpen(!open)}
      style={{
        borderLeft: `3px solid ${STATUS[tx.status]?.color || C.muted}`,
        borderBottom: `1px solid ${C.border}`,
        background: open ? "#050a14" : idx%2===0 ? C.bg : C.surface,
        cursor: "pointer",
        animation: idx===0 ? "fadeIn 0.25s ease" : "none",
      }}
    >
      {/* Main row */}
      <div style={{
        display:"grid",
        gridTemplateColumns:"130px 50px 150px 70px 80px 1fr 180px 90px",
        padding:"9px 14px", gap:8, alignItems:"center",
        fontSize:11, fontFamily:"'Courier New',monospace",
      }}>
        <span style={{color:C.cyan}}>{tx.id}</span>
        <span style={{color:C.muted}}>L{tx.lane}</span>
        <span style={{color:tx.plate?C.green:C.red, fontWeight:600}}>
          {tx.plate || "— UNREAD —"}
        </span>
        <span style={{color:C.text}}>{CLASSES[tx.cls]}</span>
        <span style={{color:C.amber}}>₹{tx.toll}</span>
        <span><ConfBar v={tx.conf} /></span>
        <span>
          {exc
            ? <span style={{color:exc.color, fontSize:10}}>{exc.label}
                {tx.queries>0 && <span style={{color:C.muted}}> ·{tx.queries}q</span>}
                {tx.rSpatial<0 && <span style={{color:C.red}}> ⚠R</span>}
              </span>
            : <span style={{color:C.green, fontSize:10}}>✓ auto</span>
          }
        </span>
        <span style={{color:C.muted, textAlign:"right"}}>
          {tx.latency.toFixed(0)}ms<br/>
          <span style={{fontSize:9}}>{age}s ago</span>
        </span>
      </div>

      {/* Expanded detail */}
      {open && (
        <div style={{
          display:"grid", gridTemplateColumns:"1fr 1fr 1fr 1fr",
          gap:12, padding:"10px 14px 14px",
          background:"#030609", borderTop:`1px solid ${C.border}`,
          fontSize:10, fontFamily:"'Courier New',monospace", color:C.muted,
        }}>
          <div>
            <div style={{color:C.cyan, marginBottom:4}}>DPP MATHEMATICS</div>
            <div>query_type: <span style={{color:C.text}}>{tx.queryType}</span></div>
            <div>log_det(L): <span style={{color:C.text}}>{tx.dppLogDet.toFixed(4)}</span></div>
            <div>keyframes: <span style={{color:C.text}}>k=3</span></div>
          </div>
          <div>
            <div style={{color:C.cyan, marginBottom:4}}>BEV QUERYING</div>
            <div>queries: <span style={{color:C.text}}>{tx.queries}</span></div>
            <div>R_spatial: <span style={{color:tx.rSpatial<0?C.red:C.green}}>
              {tx.rSpatial.toFixed(1)}</span></div>
            <div>grounded: <span style={{color:tx.rSpatial===0?C.green:C.red}}>
              {tx.rSpatial===0?"ALL VALID":"VIOLATION"}</span></div>
          </div>
          <div>
            <div style={{color:C.cyan, marginBottom:4}}>LATENCY SPLIT</div>
            <div>Stage 1 (DPP): <span style={{color:C.text}}>{tx.stage1.toFixed(0)}ms</span></div>
            <div>Stage 2 (MCoT): <span style={{color:C.text}}>{tx.stage2.toFixed(0)}ms</span></div>
            <div>Total: <span style={{color:tx.latency<800?C.green:C.red}}>{tx.latency.toFixed(0)}ms</span></div>
          </div>
          <div>
            <div style={{color:C.cyan, marginBottom:4}}>DISPOSITION</div>
            <StatusBadge status={tx.status} />
            {tx.excType && <div style={{marginTop:4}}>exc: {tx.excType}</div>}
            <div>axles: <span style={{color:C.text}}>{tx.axles}</span></div>
          </div>
        </div>
      )}
    </div>
  );
}

// ── BEV Visualiser ────────────────────────────────────────────────────────────
function BEVMap({ recentTxns }) {
  const cameras = [
    {name:"FRONT",    x:50, y:18, role:"plate"},
    {name:"REAR",     x:50, y:82, role:"plate"},
    {name:"SIDE_L",   x:8,  y:50, role:"axle"},
    {name:"SIDE_R",   x:92, y:50, role:"axle"},
    {name:"OVERHEAD", x:50, y:50, role:"overhead"},
    {name:"ZOOM",     x:50, y:10, role:"zoom"},
  ];
  const roleColors = { plate:C.green, axle:C.amber, overhead:C.cyan, zoom:C.purple };

  return (
    <div style={{
      background:C.surface, border:`1px solid ${C.border}`,
      borderRadius:8, padding:12,
    }}>
      <div style={{fontSize:9, color:C.muted, letterSpacing:"0.12em",
                   textTransform:"uppercase", fontFamily:"'Courier New',monospace",
                   marginBottom:8}}>
        BEV MAP — GANTRY G001
      </div>
      <svg viewBox="0 0 100 100" style={{width:"100%", height:140}}>
        {/* Road */}
        <rect x="20" y="0" width="60" height="100" fill="#0a1525" rx="2"/>
        {/* Lane lines */}
        {[35,50,65].map(x=>(
          <line key={x} x1={x} y1="0" x2={x} y2="100"
                stroke={C.border} strokeWidth="0.5" strokeDasharray="4,3"/>
        ))}
        {/* Gantry centre */}
        <line x1="20" y1="50" x2="80" y2="50" stroke={C.dim} strokeWidth="1"/>
        {/* Camera positions */}
        {cameras.map(cam=>(
          <g key={cam.name}>
            <circle cx={cam.x} cy={cam.y} r="4"
                    fill={roleColors[cam.role]+"33"}
                    stroke={roleColors[cam.role]} strokeWidth="0.8"/>
            <circle cx={cam.x} cy={cam.y} r="1.5" fill={roleColors[cam.role]}/>
            <text x={cam.x+5} y={cam.y+1.5} fontSize="3.5"
                  fill={roleColors[cam.role]} fontFamily="monospace">{cam.name}</text>
          </g>
        ))}
        {/* Recent BEV queries */}
        {recentTxns.slice(0,3).filter(t=>t.queries>0).map((t,i)=>(
          <circle key={t.id} cx={30+i*20} cy={50} r="3"
                  fill="none" stroke={t.rSpatial<0?C.red:C.green}
                  strokeWidth="0.8" opacity={1-i*0.3}
                  strokeDasharray={t.rSpatial<0?"3,2":"none"}/>
        ))}
      </svg>
    </div>
  );
}

// ── Main App ──────────────────────────────────────────────────────────────────
export default function MLFFDashboard() {
  const { txns, metrics } = useLiveTransactions();
  const [filter, setFilter] = useState("all");

  const filtered = txns.filter(t => {
    if (filter==="auto") return t.status==="AUTO_PROCESSED";
    if (filter==="flag") return t.status==="SOFT_FLAG";
    if (filter==="review") return t.status==="REVIEW_REQUIRED";
    if (filter==="exc") return !!t.excType;
    return true;
  });

  const autoRate = metrics.total>0 ? (metrics.auto/metrics.total*100).toFixed(1) : "—";
  const excRes = metrics.total>0
    ? (metrics.resolved / Math.max(metrics.total-metrics.auto,1)*100).toFixed(0)
    : "—";

  return (
    <div style={{
      minHeight:"100vh", background:C.bg, color:C.text,
      fontFamily:"'Courier New',monospace",
    }}>
      <style>{`
        @keyframes fadeIn { from{opacity:0;transform:translateY(-6px)} to{opacity:1;transform:none} }
        @keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.3} }
        ::-webkit-scrollbar{width:3px;background:${C.bg}}
        ::-webkit-scrollbar-thumb{background:${C.dim};border-radius:2px}
      `}</style>

      {/* Header */}
      <div style={{
        padding:"12px 20px", borderBottom:`1px solid ${C.border}`,
        background:`linear-gradient(90deg, ${C.bg} 0%, #06101f 100%)`,
        display:"flex", alignItems:"center", justifyContent:"space-between",
        position:"sticky", top:0, zIndex:100,
      }}>
        <div style={{display:"flex", alignItems:"center", gap:14}}>
          <div style={{
            width:32, height:32, borderRadius:6,
            background:`linear-gradient(135deg, ${C.green}, ${C.blue})`,
            display:"flex", alignItems:"center", justifyContent:"center",
            fontSize:14, fontWeight:700, color:"#000",
          }}>MV</div>
          <div>
            <div style={{fontSize:13, fontWeight:700, color:C.bright,
                         letterSpacing:"0.02em"}}>MLFF-VISION</div>
            <div style={{fontSize:9, color:C.muted, letterSpacing:"0.14em"}}>
              EAGLEVISION · SPF-DPP · SPATIAL MCOT · NH-48 G001
            </div>
          </div>
        </div>
        <div style={{display:"flex", alignItems:"center", gap:20, fontSize:10}}>
          <span style={{color:C.muted}}>
            SLA: <span style={{color:metrics.avgLatency<800?C.green:C.red}}>
              {metrics.avgLatency.toFixed(0)}ms
            </span>
          </span>
          <span style={{color:C.muted}}>
            AUTO: <span style={{color:C.green}}>{autoRate}%</span>
          </span>
          <span style={{display:"flex", alignItems:"center", gap:5}}>
            <span style={{
              width:6, height:6, borderRadius:"50%", background:C.green,
              animation:"blink 2s infinite", display:"inline-block",
            }}/>
            <span style={{color:C.green, fontSize:9}}>LIVE</span>
          </span>
        </div>
      </div>

      {/* Metrics strip */}
      <div style={{
        display:"grid", gridTemplateColumns:"repeat(5,1fr)",
        gap:10, padding:"14px 20px",
      }}>
        <KVMetric label="Transactions" value={metrics.total.toLocaleString()}
                  sub="total events" accent={C.blue}/>
        <KVMetric label="Auto Rate" value={`${autoRate}%`}
                  sub={`${metrics.auto} auto-processed`} accent={C.green}/>
        <KVMetric label="Exc Resolved" value={`${excRes}%`}
                  sub={`${metrics.resolved} by spatial MCoT`} accent={C.amber}/>
        <KVMetric label="Review Queue" value={metrics.review}
                  sub="human required" accent={C.red}/>
        <KVMetric label="Avg Latency" value={`${metrics.avgLatency.toFixed(0)}ms`}
                  sub="SLA target: 800ms" accent={C.purple}/>
      </div>

      {/* Two-column layout: BEV map + exception breakdown */}
      <div style={{display:"grid", gridTemplateColumns:"220px 1fr", gap:10, padding:"0 20px 10px"}}>
        <BEVMap recentTxns={txns}/>
        <div style={{
          background:C.surface, border:`1px solid ${C.border}`,
          borderRadius:8, padding:12,
          display:"grid", gridTemplateColumns:"repeat(3,1fr)", gap:8, alignContent:"start",
        }}>
          <div style={{
            gridColumn:"1/-1", fontSize:9, color:C.muted,
            letterSpacing:"0.12em", textTransform:"uppercase", marginBottom:4,
          }}>
            EXCEPTION BREAKDOWN (live)
          </div>
          {Object.entries(EXC).map(([key, exc]) => {
            const count = txns.filter(t=>t.excType===key).length;
            const resolved = txns.filter(t=>t.excType===key&&t.status==="AUTO_PROCESSED").length;
            return (
              <div key={key} style={{
                background:C.bg, border:`1px solid ${C.border}`,
                borderLeft:`3px solid ${exc.color}`,
                borderRadius:4, padding:"8px 10px",
              }}>
                <div style={{color:exc.color, fontSize:10, fontWeight:700}}>{exc.label}</div>
                <div style={{color:C.text, fontSize:18, marginTop:2}}>{count}</div>
                <div style={{fontSize:9, color:C.muted}}>
                  {resolved}/{count} resolved
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Filter bar */}
      <div style={{
        display:"flex", gap:6, padding:"10px 20px",
        borderBottom:`1px solid ${C.border}`, borderTop:`1px solid ${C.border}`,
        background:C.surface,
      }}>
        {[
          ["all","All"],["auto","✓ Auto"],["flag","⚑ Soft Flag"],
          ["review","🔍 Review"],["exc","⚡ Exceptions"]
        ].map(([k,label])=>(
          <button key={k} onClick={()=>setFilter(k)} style={{
            padding:"5px 12px", background:filter===k?`${C.green}18`:"transparent",
            border:`1px solid ${filter===k?C.green:C.border}`,
            borderRadius:4, color:filter===k?C.green:C.muted,
            fontSize:9, cursor:"pointer", letterSpacing:"0.1em",
          }}>{label}</button>
        ))}
        <span style={{marginLeft:"auto", fontSize:9, color:C.muted, alignSelf:"center"}}>
          {filtered.length} records
        </span>
      </div>

      {/* Table header */}
      <div style={{
        display:"grid",
        gridTemplateColumns:"130px 50px 150px 70px 80px 1fr 180px 90px",
        padding:"6px 14px", gap:8, fontSize:8, color:C.dim,
        letterSpacing:"0.14em", textTransform:"uppercase",
        borderBottom:`1px solid ${C.border}`, background:C.surface,
      }}>
        <span>TXN ID</span><span>LANE</span><span>PLATE</span><span>CLASS</span>
        <span>TOLL</span><span>CONFIDENCE</span><span>STATUS / EXCEPTION</span>
        <span style={{textAlign:"right"}}>LATENCY</span>
      </div>

      {/* Transaction rows */}
      <div style={{maxHeight:"calc(100vh - 420px)", overflowY:"auto"}}>
        {filtered.slice(0,150).map((tx, i) => (
          <TxRow key={tx.id} tx={tx} idx={i}/>
        ))}
        {filtered.length===0 && (
          <div style={{padding:48, textAlign:"center", color:C.dim, fontSize:11}}>
            No transactions match this filter
          </div>
        )}
      </div>

      {/* Footer */}
      <div style={{
        position:"fixed", bottom:0, left:0, right:0,
        background:C.bg, borderTop:`1px solid ${C.border}`,
        padding:"8px 20px", display:"flex", gap:20,
        fontSize:9, color:C.muted, alignItems:"center",
      }}>
        <span>R_spatial violations: <span style={{color:C.red}}>
          {txns.filter(t=>t.rSpatial<0).length}
        </span></span>
        <span>SLA &lt;800ms: <span style={{color:C.green}}>
          {txns.filter(t=>t.latency<800).length}/{txns.length}
        </span></span>
        <span>K_view PSD: <span style={{color:C.green}}>✓</span></span>
        <span style={{marginLeft:"auto"}}>
          EagleVision SPF-DPP + Spatial MCoT — MLFF-Vision v1.0
        </span>
      </div>
    </div>
  );
}
