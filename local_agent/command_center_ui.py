"""Aero Fluent Aurora HTML/CSS/JS shell for the loopback Command Center dashboard.

Zero external CDNs, zero extra dependencies, strict CSP compatible (inline style/script + 'self').
All dynamic values are escaped via esc() before DOM insertion.
"""

from __future__ import annotations

COMMAND_CENTER_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Aero 3.0 — AI Agent Command Center</title>
<link rel="icon" type="image/svg+xml" href="/aero-logo.svg">
<style>
:root{
  color-scheme:dark;
  --bg:#101827;
  --surface:#182437;
  --surface-2:#141f31;
  --input:#1E2D42;
  --line:rgba(148,163,184,.18);
  --line-strong:rgba(103,232,249,.38);
  --acc:#67E8F9;
  --sec:#818CF8;
  --ok:#34D399;
  --warn:#FBBF24;
  --err:#F87171;
  --fg:#F1F5F9;
  --mut:#94A3B8;
  --radius:14px;
  --radius-sm:9px;
  --shadow:0 12px 30px rgba(0,0,0,.28);
}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:radial-gradient(circle at 12% 8%,rgba(103,232,249,.10),transparent 36%),radial-gradient(circle at 88% 92%,rgba(129,140,248,.10),transparent 40%),var(--bg);color:var(--fg);font:14px/1.45 "Segoe UI Variable","Segoe UI",system-ui,-apple-system,sans-serif;overflow:hidden}
button:focus-visible,input:focus-visible,a:focus-visible,[tabindex]:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
.shell{display:grid;grid-template-columns:236px 1fr;height:100vh}
aside{background:var(--surface-2);border-right:1px solid var(--line);display:flex;flex-direction:column;padding:16px 12px;gap:14px;overflow-y:auto}
.brand{display:flex;align-items:center;gap:10px;padding:4px 6px}
.brand img{width:34px;height:34px;border-radius:9px;flex:none}
.brand-t{font-size:16px;font-weight:700;letter-spacing:-.02em;color:var(--fg);line-height:1.15}
.brand-s{font-size:11px;color:var(--mut)}
nav{display:flex;flex-direction:column;gap:4px;flex:1}
.navbtn{display:flex;align-items:center;justify-content:space-between;width:100%;padding:9px 11px;border-radius:var(--radius-sm);border:1px solid transparent;background:transparent;color:var(--mut);cursor:pointer;font-size:13px;font-weight:500;text-align:left;transition:background .15s,color .15s,border-color .15s}
.navbtn:hover{background:rgba(103,232,249,.08);color:var(--fg)}
.navbtn.active{background:linear-gradient(90deg,rgba(103,232,249,.16),rgba(129,140,248,.12));border-color:var(--line-strong);color:var(--fg)}
.nav-kbd{font-size:10px;color:var(--mut);opacity:.7;margin-left:6px}
.badge{font-size:11px;padding:1px 7px;border-radius:99px;background:rgba(251,191,36,.18);color:var(--warn);font-weight:600}
.badge.err{background:rgba(248,113,113,.2);color:var(--err)}
.side-foot{border-top:1px solid var(--line);padding-top:12px;display:flex;flex-direction:column;gap:7px}
.main{display:flex;flex-direction:column;min-width:0;height:100vh}
header{display:flex;align-items:center;justify-content:space-between;padding:12px 22px;border-bottom:1px solid var(--line);background:rgba(20,31,49,.82);backdrop-filter:blur(10px);gap:12px;flex-wrap:wrap}
.hdr-left{display:flex;align-items:center;gap:10px;min-width:0;flex-wrap:wrap}
.dot{width:10px;height:10px;border-radius:50%;background:var(--mut);box-shadow:0 0 0 3px rgba(148,163,184,.16);flex:none}
.dot.on{background:var(--ok);box-shadow:0 0 0 3px rgba(52,211,153,.22),0 0 12px rgba(52,211,153,.45)}
.dot.warn{background:var(--warn);box-shadow:0 0 0 3px rgba(251,191,36,.22)}
.dot.err{background:var(--err);box-shadow:0 0 0 3px rgba(248,113,113,.22)}
#viewTitle{font-size:16px;font-weight:650;color:var(--fg)}
#msg{color:var(--acc);font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:300px}
#msg.err{color:var(--err)}
#msg.ok{color:var(--ok)}
.scroll{flex:1;overflow-y:auto;padding:20px 22px 40px}
.scroll::-webkit-scrollbar{width:8px;height:8px}
.scroll::-webkit-scrollbar-thumb{background:rgba(148,163,184,.28);border-radius:99px}
.scroll::-webkit-scrollbar-track{background:transparent}
.view{display:none;max-width:1320px;margin:0 auto;gap:16px;grid-template-columns:repeat(2,minmax(0,1fr))}
.view.active{display:grid}
.card{background:var(--surface);border:1px solid var(--line);border-radius:var(--radius);padding:16px 18px;box-shadow:var(--shadow);min-width:0}
.card.wide{grid-column:1/-1}
.hero{background:linear-gradient(135deg,rgba(103,232,249,.12),var(--surface) 52%,rgba(129,140,248,.13));border-color:var(--line-strong)}
.card-hdr{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:10px;flex-wrap:wrap}
.card h2{font-size:11.5px;text-transform:uppercase;letter-spacing:.08em;color:var(--mut);margin:0;font-weight:700}
.hero-title{font-size:19px;font-weight:700;letter-spacing:-.02em;margin:0;color:var(--fg)}
.hero-sub{font-size:12.5px;color:var(--mut);margin-top:3px}
.tag{font-size:10px;font-weight:650;letter-spacing:.05em;text-transform:uppercase;padding:2px 6px;border-radius:5px;border:1px solid var(--line);color:var(--mut);background:var(--input)}
.tag.live{color:var(--ok);border-color:rgba(52,211,153,.4);background:rgba(52,211,153,.1)}
.tag.cached{color:var(--acc);border-color:rgba(103,232,249,.35);background:rgba(103,232,249,.09)}
.tag.hist{color:var(--sec);border-color:rgba(129,140,248,.38);background:rgba(129,140,248,.1)}
.tag.off{color:var(--mut);border-color:var(--line)}
.cmd-bar{display:flex;gap:8px;flex-wrap:wrap}
.cmd-bar input{flex:1;min-width:220px;background:var(--input);color:var(--fg);border:1px solid var(--line);border-radius:var(--radius-sm);padding:10px 13px;font-size:13.5px}
#cmdOut{margin-top:9px;font-size:12px;color:var(--fg);background:var(--input);border:1px solid var(--line);border-radius:var(--radius-sm);padding:9px 11px;display:none;white-space:pre-wrap;overflow-wrap:anywhere;text-align:left}
#cmdOut.ok{border-color:rgba(52,211,153,.45);color:#d1fae5}
#cmdOut.err{border-color:rgba(248,113,113,.45);color:#fee2e2}
#cmdHist{margin-top:9px;display:flex;flex-direction:column;gap:6px}
.cmd-item{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:7px 10px;border:1px solid var(--line);border-radius:var(--radius-sm);background:var(--surface-2);font-size:12px}
.kv{display:flex;justify-content:space-between;align-items:flex-start;gap:14px;padding:6px 0;border-bottom:1px solid rgba(148,163,184,.1)}
.kv>span:first-child{color:var(--mut);flex:none;font-size:12.5px}
.kv:last-child{border-bottom:none}
.mono{font-family:ui-monospace,Consolas,monospace;font-size:12px;text-align:right;overflow-wrap:anywhere;color:var(--fg)}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{text-align:left;padding:7px 6px;border-bottom:1px solid rgba(148,163,184,.12);vertical-align:top}
th{color:var(--mut);font-weight:600;font-size:11.5px;text-transform:uppercase;letter-spacing:.04em}
td.num,th.num{text-align:right;font-family:ui-monospace,Consolas,monospace}
.tbl-wrap{overflow-x:auto}
button{background:var(--input);color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:6.5px 11px;cursor:pointer;font-size:12px;font-weight:500;transition:background .15s,border-color .15s,filter .15s}
button:hover{border-color:var(--acc);background:#253752}
button:disabled{opacity:.48;cursor:not-allowed}
button.pri{background:linear-gradient(90deg,#0891b2,#6366f1);border-color:transparent;color:#fff;font-weight:600}
button.pri:hover{filter:brightness(1.1)}
button.ok{border-color:rgba(52,211,153,.55);color:var(--ok)}
button.warn{border-color:rgba(251,191,36,.55);color:var(--warn)}
button.err{border-color:rgba(248,113,113,.55);color:var(--err)}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.pill{display:inline-flex;align-items:center;gap:4px;padding:2px 8px;border-radius:99px;font-size:11px;background:var(--input);color:var(--mut);border:1px solid var(--line);font-weight:500}
.pill.ok{background:rgba(52,211,153,.14);color:var(--ok);border-color:rgba(52,211,153,.35)}
.pill.err{background:rgba(248,113,113,.16);color:var(--err);border-color:rgba(248,113,113,.38)}
.pill.warn{background:rgba(251,191,36,.16);color:var(--warn);border-color:rgba(251,191,36,.38)}
.pill.acc{background:rgba(103,232,249,.12);color:var(--acc);border-color:rgba(103,232,249,.32)}
.pill.sec{background:rgba(129,140,248,.14);color:var(--sec);border-color:rgba(129,140,248,.34)}
.metric-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px;margin-top:8px}
.stat{background:var(--surface-2);border:1px solid var(--line);border-radius:var(--radius-sm);padding:10px 12px}
.stat-k{font-size:11px;color:var(--mut);text-transform:uppercase;letter-spacing:.05em}
.stat-v{font-size:18px;font-weight:700;color:var(--fg);margin-top:2px;font-family:ui-monospace,Consolas,monospace}
.stat-s{font-size:11px;color:var(--mut);margin-top:2px}
.progress{height:7px;background:var(--input);border-radius:99px;overflow:hidden;margin:8px 0}
.progress>div{height:100%;background:linear-gradient(90deg,var(--acc),var(--sec));border-radius:99px;transition:width .25s}
.err-item{border:1px solid var(--line);background:var(--surface-2);border-radius:var(--radius-sm);padding:10px 12px;margin-bottom:8px;display:flex;justify-content:space-between;gap:12px;align-items:flex-start;flex-wrap:wrap}
.err-item.danger{border-left:3px solid var(--err)}
.err-item.warning{border-left:3px solid var(--warn)}
.err-hint{font-size:11.5px;color:var(--mut);margin-top:4px}
.spark-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px;margin-top:10px}
.spark-box{background:var(--surface-2);border:1px solid var(--line);border-radius:var(--radius-sm);padding:10px}
.spark-box svg{width:100%;height:44px;display:block;margin-top:4px}
.seg{display:inline-flex;background:var(--input);border:1px solid var(--line);border-radius:8px;padding:2px;gap:2px}
.seg button{border:none;background:transparent;padding:4px 10px;border-radius:6px;color:var(--mut)}
.seg button.active{background:var(--surface);color:var(--acc)}
input[type=text],input[type=number],input:not([type]),select{background:var(--input);color:var(--fg);border:1px solid var(--line);border-radius:7px;padding:6px 9px}
select:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
.vc-form{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px;margin-top:12px;padding-top:12px;border-top:1px solid var(--line);align-items:end}
.vc-field{display:flex;flex-direction:column;gap:4px;font-size:11.5px;color:var(--mut)}
.vc-field select{width:100%;font-size:12.5px}
.empty{color:var(--mut);font-size:12.5px}
.modal-bg{position:fixed;inset:0;background:rgba(7,12,20,.72);backdrop-filter:blur(4px);display:none;align-items:center;justify-content:center;z-index:99;padding:16px}
.modal-bg.open{display:flex}
.modal{background:var(--surface);border:1px solid var(--line-strong);border-radius:var(--radius);padding:20px;max-width:420px;width:100%;box-shadow:0 24px 60px rgba(0,0,0,.5)}
.modal h3{margin:0 0 8px;font-size:16px;color:var(--fg)}
.modal p{margin:0 0 16px;font-size:13px;color:var(--mut)}
.mode-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px;margin-top:8px}
.mode-card{background:var(--surface-2);border:1px solid var(--line);border-radius:var(--radius-sm);padding:12px;text-align:left;cursor:pointer;display:flex;flex-direction:column;gap:5px}
.mode-card:hover{border-color:var(--acc)}
.mode-card.active.safe{border-color:var(--ok);background:rgba(52,211,153,.10)}
.mode-card.active.review{border-color:var(--acc);background:rgba(103,232,249,.10)}
.mode-card.active.auto{border-color:var(--sec);background:rgba(129,140,248,.12)}
.mode-card.active.turbo{border-color:var(--warn);background:rgba(251,191,36,.12)}
.inv-list{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:6px;margin-top:8px;font-size:12px;color:var(--fg)}
.inv-item{background:var(--surface-2);border:1px solid var(--line);border-radius:7px;padding:6px 9px}
.apr-card{border:1px solid var(--line);background:var(--surface-2);border-radius:var(--radius-sm);padding:11px 12px;margin-bottom:8px}
.apr-card.critical,.apr-card.high_risk{border-left:3px solid var(--err)}
.apr-card.medium_risk{border-left:3px solid var(--warn)}
.apr-card.low_risk,.apr-card.read_only{border-left:3px solid var(--ok)}
@media(max-width:960px){.view{grid-template-columns:1fr}.shell{grid-template-columns:1fr;grid-template-rows:auto 1fr}aside{flex-direction:row;flex-wrap:wrap;padding:10px;border-right:none;border-bottom:1px solid var(--line)}nav{flex-direction:row;flex-wrap:wrap}.navbtn{width:auto;padding:5px 10px;font-size:12px;white-space:nowrap}.nav-kbd{display:none}.side-foot{border-top:none;padding-top:0;flex-direction:row}}
</style>
</head>
<body>
<div class="shell">
  <aside aria-label="Primary Navigation">
    <div class="brand">
      <img src="/aero-logo.svg" alt="Aero logo">
      <div><div class="brand-t">Aero 3.0</div><div class="brand-s">AI Agent Command Center</div></div>
    </div>
    <nav id="navMenu" role="tablist">
      <button class="navbtn active" role="tab" data-view="home" onclick="showView('home', this)" title="Alt+1"><span>Overview</span><span class="nav-kbd">1</span></button>
      <button class="navbtn" role="tab" data-view="voice" onclick="showView('voice', this)" title="Alt+2"><span>Voice &amp; Perf</span><span class="nav-kbd">2</span></button>
      <button class="navbtn" role="tab" data-view="errors" onclick="showView('errors', this)" title="Alt+3"><span>Error Center</span><span class="badge err" id="errBadge" style="display:none">0</span></button>
      <button class="navbtn" role="tab" data-view="history" onclick="showView('history', this)" title="Alt+4"><span>Chat &amp; History</span><span class="nav-kbd">4</span></button>
      <button class="navbtn" role="tab" data-view="missions" onclick="showView('missions', this)" title="Alt+5"><span>Missions &amp; Replay</span><span class="nav-kbd">5</span></button>
      <button class="navbtn" role="tab" data-view="vision" onclick="showView('vision', this)" title="Alt+6"><span>Vision &amp; System</span><span class="nav-kbd">6</span></button>
      <button class="navbtn" role="tab" data-view="security" onclick="showView('security', this)" title="Alt+7"><span>Approvals &amp; Vault</span><span class="badge" id="aprBadge" style="display:none">0</span></button>
      <button class="navbtn" role="tab" data-view="jobs" onclick="showView('jobs', this)" title="Alt+8"><span>Jobs &amp; AutoApply</span><span class="nav-kbd">8</span></button>
      <button class="navbtn" role="tab" data-view="safety" onclick="showView('safety', this)" title="Alt+9"><span>Safety &amp; Autonomy</span><span class="nav-kbd">9</span></button>
    </nav>
    <div class="side-foot">
      <button onclick="openBar()" title="Open compact always-on-top bar">Floating Control Bar</button>
      <button class="err" onclick="confirmAction('Exit Aero App','Stop voice standby and close the Aero desktop window?',shutdownApp)" title="Stop standby and close window">Exit Aero App</button>
    </div>
  </aside>

  <div class="main">
    <header>
      <div class="hdr-left">
        <span class="dot" id="voiceDot" aria-hidden="true"></span>
        <span id="viewTitle">Overview</span>
        <span class="pill" id="voicePill">Checking…</span>
        <span class="pill" id="modePill" title="Click to open Safety &amp; Autonomy controls" style="cursor:pointer" onclick="showViewById('safety')">MODE: …</span>
        <span class="pill" id="pressurePill" title="Host RAM / Commit / VRAM / CPU pressure">Host: …</span>
      </div>
      <div class="row">
        <span id="msg" role="status" aria-live="polite">Loading...</span>
        <button onclick="refresh(true)" title="Force fresh telemetry probe (R)">Refresh</button>
        <button onclick="probeMcp()" title="Probe configured MCP servers">Probe MCP</button>
        <button class="warn" onclick="confirmAction('Unload Ollama Model','Unload loaded local Ollama model from RAM/VRAM?',unloadOllama)" title="Free RAM/VRAM used by Ollama">Unload Ollama</button>
      </div>
    </header>

    <div class="scroll">
      <!-- 1. OVERVIEW -->
      <section class="view active" id="view-home" aria-label="Command Center Overview">
        <div class="card wide hero">
          <div class="row" style="justify-content:space-between;align-items:flex-start">
            <div>
              <div class="row" style="margin-bottom:4px">
                <h1 class="hero-title" id="heroState">Aero Voice Standby</h1>
                <span class="tag off" id="heroTag" title="Actual voice worker lifecycle state">VOICE: STOPPED</span>
                <span class="tag live" id="dashTag" title="Dashboard API polling connectivity">DASH: CONNECTED</span>
                <span class="tag off" id="micTag" title="Microphone availability (separate from worker state)">MIC: UNKNOWN</span>
              </div>
              <div class="hero-sub" id="heroSub">Say "Hey Aero" or press Ctrl+Alt+Space anytime. Runs locally with zero console window.</div>
            </div>
            <div class="row">
              <button class="pri" id="btnStartVoice" onclick="voiceCtrl('start')">Start Standby</button>
              <button class="err" id="btnStopVoice" onclick="confirmAction('Stop Voice Standby','Pause local wake-word listening until restarted?',()=>voiceCtrl('stop'))">Stop Standby</button>
            </div>
          </div>
          <div style="margin-top:14px;font-size:11px;text-transform:uppercase;letter-spacing:.07em;color:var(--mut);font-weight:700">Quick Command</div>
          <form class="cmd-bar" style="margin-top:6px" onsubmit="return runCmd(event, false)">
            <input id="cmdInput" type="text" aria-label="Quick command input" onkeydown="cmdInputKey(event)" placeholder="Type a command (e.g. open chrome and search youtube, open downloads, screenshot lo, hi)..." autocomplete="off">
            <button type="button" onclick="runCmd(event, true)" title="Route without executing">Preview</button>
            <button type="submit" class="pri">Run</button>
          </form>
          <div id="cmdOut" class="mono"></div>
          <div id="cmdHist"></div>
        </div>

        <div class="card">
          <div class="card-hdr"><h2>Active Mission</h2><span class="tag live" title="Real MissionEngine task state">MISSION ENGINE</span></div>
          <div id="activeMissionCard"><div class="empty">Checking active missions…</div></div>
        </div>

        <div class="card">
          <div class="card-hdr"><h2>Actionable Alerts</h2><button onclick="showViewById('errors')">Open Error Center</button></div>
          <div id="homeAlerts"><div class="empty">No active operational alerts.</div></div>
        </div>

        <div class="card">
          <div class="card-hdr">
            <h2>Mic, Voice &amp; Personal OS</h2>
            <button onclick="showViewById('voice')" title="Change microphone, STT provider, and language">Change Mic / STT</button>
          </div>
          <div id="voice"></div>
        </div>

        <div class="card">
          <div class="card-hdr">
            <h2>AI Providers &amp; Routing</h2>
            <button onclick="showViewById('vision')" title="Change AI mode, models, and cooldowns">Change AI / Models</button>
          </div>
          <div id="brain"></div>
        </div>

        <div class="card wide">
          <div class="card-hdr"><h2>Resources &amp; Ollama</h2><span class="tag cached" title="RAM/Commit cached 3s, VRAM 15s, in-memory trend buffer">CACHED</span></div>
          <div id="res"></div>
          <div id="homeTrends" class="spark-grid"></div>
        </div>
      </section>

      <!-- 2. VOICE HEALTH & PERFORMANCE -->
      <section class="view" id="view-voice" aria-label="Voice Health and Performance">
        <div class="card wide">
          <div class="card-hdr">
            <h2>Voice Health Center</h2>
            <div class="row">
              <span class="tag live">LIVE STATE</span>
              <span class="tag cached">15s MIC CACHE</span>
            </div>
          </div>
          <div id="voiceHealthGrid"></div>
          <form class="vc-form" onsubmit="return saveVoiceConfig(event)">
            <label class="vc-field">Microphone
              <select id="vcMic" aria-label="Preferred microphone" onchange="window.__AERO_VC_DIRTY=true"></select>
            </label>
            <label class="vc-field">STT Provider
              <select id="vcSttProv" aria-label="STT provider" onchange="window.__AERO_VC_DIRTY=true">
                <option value="auto">Auto (Groq → Gemini → Local)</option>
                <option value="groq">Groq (fallback Local)</option>
                <option value="gemini">Gemini (fallback Local)</option>
                <option value="local">Local Whisper only</option>
              </select>
            </label>
            <label class="vc-field">STT Language
              <select id="vcSttLang" aria-label="STT language" onchange="window.__AERO_VC_DIRTY=true">
                <option value="auto">Auto (EN / Hinglish / HI)</option>
                <option value="en">English (en)</option>
                <option value="hi">Hindi / Hinglish (hi)</option>
              </select>
            </label>
            <div class="row">
              <button type="submit" class="pri" id="vcSaveBtn">Save Mic &amp; STT</button>
              <button type="button" onclick="window.__AERO_VC_DIRTY=false;refresh(true)" title="Rescan connected microphones (Bluetooth / USB)">Rescan Mics</button>
            </div>
          </form>
          <div id="vcMsg" class="empty" style="margin-top:6px"></div>
          <div class="row" style="margin-top:12px">
            <button class="pri" onclick="voiceCtrl('start')">Start Standby</button>
            <button class="err" onclick="confirmAction('Stop Voice Standby','Stop listening for the wake word?',()=>voiceCtrl('stop'))">Stop Standby</button>
            <span class="empty">Aero never silently substitutes a different mic when a saved headset is explicitly requested.</span>
          </div>
        </div>

        <div class="card wide">
          <div class="card-hdr">
            <h2>Voice Latency Breakdown (p50 / p95)</h2>
            <div class="row">
              <div class="seg" role="group" aria-label="Latency window">
                <button id="perfBtnHist" class="active" onclick="setPerfMode('historical')">Historical</button>
                <button id="perfBtnSess" onclick="setPerfMode('session')">Current Session</button>
              </div>
              <span class="tag hist" id="perfMeta">n=0</span>
            </div>
          </div>
          <div id="voicePerfTable"></div>
          <div id="voiceDiagSummary" style="margin-top:10px"></div>
        </div>
      </section>

      <!-- 3. ERROR CENTER -->
      <section class="view" id="view-errors" aria-label="Operational Error Center">
        <div class="card wide">
          <div class="card-hdr">
            <h2>Operational Error Center</h2>
            <div class="row">
              <span class="tag hist">SCRUBBED</span>
              <span class="empty">Greetings ("hi", "hello", "hlo") are treated conversationally and excluded.</span>
            </div>
          </div>
          <div id="errFilters" class="row" style="margin-bottom:12px"></div>
          <div id="errorList"><div class="empty">No operational errors recorded.</div></div>
        </div>
        <div class="card wide">
          <div class="card-hdr"><h2>Recent Command History (Separated)</h2><span class="tag hist">LAST 25</span></div>
          <div id="cmdHistoryOnly"></div>
        </div>
      </section>

      <!-- 4. CHAT & HISTORY (preserved) -->
      <section class="view" id="view-history" aria-label="Chat and History">
        <div class="card wide">
          <div class="card-hdr">
            <h2>Voice &amp; AI Conversation Log</h2>
            <div class="row">
              <span class="pill" id="histCount">0 turns</span>
              <input id="histSearch" type="text" placeholder="Search chat, AI reply, app..." oninput="renderHistory()" style="min-width:220px" aria-label="Search chat history">
            </div>
          </div>
          <div id="chatHistory"></div>
        </div>
        <div class="card wide"><h2>Saved Command Episodes (Memory)</h2><div id="episodesList"></div></div>
      </section>

      <!-- 5. MISSIONS & REPLAY -->
      <section class="view" id="view-missions" aria-label="Missions and Trace Replay">
        <div class="card wide">
          <div class="card-hdr">
            <h2>Active Missions (Aero 3.0)</h2>
            <button onclick="runReplay()">Run Trace Replay (0 Side Effects)</button>
          </div>
          <div id="missions" class="tbl-wrap"></div>
        </div>
        <div class="card wide"><h2>Generated Artifacts &amp; Lineage</h2><div id="artifacts" class="tbl-wrap"></div></div>
        <div class="card wide" id="replayBox" style="display:none"><h2>Offline Trace Replay (0 Side Effects)</h2><div id="replayOut" class="tbl-wrap"></div></div>
      </section>

      <!-- 6. VISION & SYSTEM -->
      <section class="view" id="view-vision" aria-label="Desktop Vision, AI Providers, and System">
        <div class="card">
          <div class="card-hdr"><h2>Desktop &amp; Live Vision</h2><span class="tag off" id="visionTag">OFF</span></div>
          <div id="visionCard"></div>
        </div>
        <div class="card">
          <div class="card-hdr"><h2>AI Provider Diagnostics</h2><span class="tag cached">NO SECRETS</span></div>
          <div id="providerDiag"></div>
          <form class="vc-form" onsubmit="return saveBrainConfig(event)">
            <label class="vc-field">AI Routing Mode
              <select id="brMode" aria-label="AI routing mode" onchange="window.__AERO_BR_DIRTY=true">
                <option value="auto">Auto (Fallback Chain)</option>
                <option value="groq">Groq</option>
                <option value="gemini">Gemini</option>
                <option value="openrouter">OpenRouter</option>
                <option value="openai">OpenAI</option>
                <option value="ollama">Ollama (Local Only)</option>
              </select>
            </label>
            <label class="vc-field">Groq Model
              <input id="brGroq" type="text" aria-label="Groq model" oninput="window.__AERO_BR_DIRTY=true" placeholder="qwen/qwen3.8-27b">
            </label>
            <label class="vc-field">Gemini Model
              <input id="brGemini" type="text" aria-label="Gemini model" oninput="window.__AERO_BR_DIRTY=true" placeholder="gemini-2.5-flash">
            </label>
            <label class="vc-field">OpenRouter Model
              <input id="brOpenRouter" type="text" aria-label="OpenRouter model" oninput="window.__AERO_BR_DIRTY=true" placeholder="provider/model">
            </label>
            <label class="vc-field">OpenAI Model
              <input id="brOpenAI" type="text" aria-label="OpenAI model" oninput="window.__AERO_BR_DIRTY=true" placeholder="gpt-4o-mini">
            </label>
            <label class="vc-field">Ollama Model
              <input id="brOllama" type="text" aria-label="Ollama model" oninput="window.__AERO_BR_DIRTY=true" placeholder="qwen3.5:2b">
            </label>
            <div class="row" style="grid-column:1/-1">
              <button type="submit" class="pri" id="brSaveBtn">Save AI Settings</button>
              <button type="button" onclick="clearBrainCooldowns()">Clear Cooldowns</button>
              <button type="button" onclick="window.__AERO_BR_DIRTY=false;refresh(true)">Reset</button>
            </div>
          </form>
          <div id="brMsg" class="empty" style="margin-top:6px"></div>
          <div style="margin-top:14px;padding-top:12px;border-top:1px solid var(--line)">
            <div class="row" style="justify-content:space-between;margin-bottom:8px">
              <span style="font-size:12px;font-weight:650;color:var(--fg)">Connect API Keys (Write-Only · Local .env)</span>
              <span class="empty">Ollama needs no key</span>
            </div>
            <div id="keyStatusRow" class="row" style="margin-bottom:8px"></div>
            <form class="vc-form" onsubmit="return saveApiKey(event)">
              <label class="vc-field">Provider
                <select id="keyProv" aria-label="API key provider">
                  <option value="groq">Groq (gsk_… · Free tier)</option>
                  <option value="gemini">Gemini (AIza… / AQ.… · Free tier)</option>
                  <option value="openrouter">OpenRouter (sk-or-… · Free models)</option>
                  <option value="openai">OpenAI (sk-…)</option>
                </select>
              </label>
              <label class="vc-field">API Key (masked, never shown again)
                <input id="keyVal" type="password" autocomplete="new-password" spellcheck="false" aria-label="API key" placeholder="Paste key here">
              </label>
              <div class="row" style="grid-column:1/-1">
                <button type="submit" class="ok" id="keySaveBtn">Connect Key</button>
                <button type="button" class="err" onclick="confirmRemoveApiKey()">Remove Key</button>
              </div>
            </form>
            <div id="keyMsg" class="empty" style="margin-top:6px">Keys are saved strictly in ~/.aero/.env on this PC and never sent back to the UI.</div>
          </div>
        </div>
        <div class="card wide">
          <div class="card-hdr"><h2>Host Resources &amp; Trends</h2><span class="tag cached">60-SAMPLE BUFFER</span></div>
          <div id="resourceSummary"></div>
          <div id="systemTrends" class="spark-grid"></div>
        </div>
        <div class="card wide">
          <div class="card-hdr"><h2>Process Supervisor &amp; Resource Budget</h2><span class="tag cached">READ-ONLY</span></div>
          <div id="supervisorBudgetBox"></div>
        </div>
        <div class="card wide"><h2>GPU Process Memory (Windows PDH)</h2><div id="gpu" class="tbl-wrap"></div></div>
        <div class="card"><h2>MCP Servers</h2><div id="mcp"></div></div>
        <div class="card"><h2>Raw Audit Failures</h2><div id="fails"></div></div>
      </section>

      <!-- 7. APPROVALS & VAULT -->
      <section class="view" id="view-security" aria-label="Approvals and Vault">
        <div class="card wide">
          <div class="card-hdr">
            <h2>Approval Inbox</h2>
            <div class="row">
              <button class="ok" onclick="approveSelectedSafe()" title="Batch-approve only checked read-only/low-risk reversible items">Approve Selected Safe Steps</button>
            </div>
          </div>
          <div id="approvals" class="tbl-wrap"></div>
        </div>
        <div class="card wide">
          <div class="card-hdr">
            <h2>External AI Handoff (Gemini)</h2>
            <span class="pill" id="handoffStatePill">IDLE</span>
          </div>
          <div id="handoffPanel" class="tbl-wrap"></div>
          <div class="row" style="margin-top:8px">
            <button onclick="handoffEdit()">Edit Prompt</button>
            <button class="err" onclick="handoffCancel()">Cancel Handoff</button>
          </div>
        </div>
        <div class="card wide">
          <div class="card-hdr">
            <h2>Cognitive Core &amp; Learning Queue</h2>
            <span class="pill" id="cogModePill">shadow</span>
          </div>
          <div id="cognitiveStatus" class="tbl-wrap"></div>
          <div id="learningQueue" class="tbl-wrap" style="margin-top:8px"></div>
        </div>
        <div class="card wide"><h2>Authorized Credentials (Vault Metadata Only)</h2><div id="creds" class="tbl-wrap"></div></div>
      </section>

      <!-- 8. JOBS & AUTOAPPLY -->
      <section class="view" id="view-jobs" aria-label="Jobs and AutoApply">
        <div class="card wide"><h2>Automatic Job Application Engine (AutoApply Policy &amp; Reports)</h2><div id="autoapply" class="tbl-wrap"></div></div>
      </section>

      <!-- 9. SAFETY & AUTONOMY -->
      <section class="view" id="view-safety" aria-label="Safety Modes and Autonomy Control">
        <div class="card wide">
          <div class="card-hdr">
            <h2>Safety Guardrails &amp; Autonomy Mode</h2>
            <div class="row">
              <span class="pill ok" id="guardLockPill">Core Guardrails: LOCKED ON</span>
              <span class="pill" id="safetyScopePill">Session: —</span>
            </div>
          </div>
          <div class="mode-grid" id="modeCards"></div>
          <div class="row" style="margin-top:12px;justify-content:space-between">
            <label class="row" style="font-size:13px;cursor:pointer">
              <input type="checkbox" id="extraConfirmToggle" onchange="toggleExtraConfirm(this.checked)">
              <span>Optional extra confirmation prompts for low-risk reversible actions</span>
            </label>
            <div class="row">
              <label style="font-size:12px;color:var(--mut)">Apply scope:
                <select id="modeScope" aria-label="Mode apply scope">
                  <option value="session">Session only</option>
                  <option value="default">Persist as default</option>
                  <option value="task">Temporary (current task)</option>
                </select>
              </label>
            </div>
          </div>
          <div id="safetyStatusGrid" style="margin-top:12px"></div>
        </div>
        <div class="card">
          <div class="card-hdr"><h2>Permanently Enforced Protections</h2><span class="tag live">IMMUTABLE</span></div>
          <div class="empty">These security invariants stay ON in every mode (including Turbo) and cannot be disabled.</div>
          <div id="mandatoryInvList" class="inv-list"></div>
        </div>
        <div class="card">
          <div class="card-hdr"><h2>Mode History &amp; Last Blocked</h2><span class="tag hist">AUDIT</span></div>
          <div id="lastBlockedBox"></div>
          <div id="modeHistoryList" style="margin-top:10px"></div>
        </div>
      </section>
    </div>
  </div>
</div>

<!-- Confirmation Modal -->
<div class="modal-bg" id="confirmModal" role="dialog" aria-modal="true" aria-labelledby="confirmTitle">
  <div class="modal">
    <h3 id="confirmTitle">Confirm Action</h3>
    <p id="confirmBody">Are you sure?</p>
    <div class="row" style="justify-content:flex-end">
      <button onclick="closeConfirm()">Cancel</button>
      <button class="err" id="confirmOkBtn">Confirm</button>
    </div>
  </div>
</div>

<script>
const QS = new URLSearchParams(location.search);
const TOKEN = QS.get("t") || "";
if (QS.has("t")) history.replaceState(null, "", location.pathname);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const api = async (path, method="GET", body=null) => {
  const headers = {"X-Aero-Token": TOKEN};
  const opts = {method, headers};
  if (body !== null) {
    headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const r = await fetch(path, opts);
  const d = await r.json().catch(() => ({error: "Invalid JSON"}));
  if (!r.ok) throw new Error(d.error || d.message || ("HTTP " + r.status));
  return d;
};
const setMsg = (t, tone="") => {
  const el = document.getElementById("msg");
  const txt = String(t ?? "");
  el.textContent = txt;
  el.className = tone || (/^error:/i.test(txt) ? "err" : "");
};
const kv = (k, v) => `<div class="kv"><span>${esc(k)}</span><span class="mono">${esc(v)}</span></div>`;
const fmtTime = (ts) => ts ? new Date(Number(ts) * 1000).toLocaleTimeString() : "—";

let _pendingConfirmFn = null;
function confirmAction(title, body, fn) {
  _pendingConfirmFn = fn;
  document.getElementById("confirmTitle").textContent = title;
  document.getElementById("confirmBody").textContent = body;
  document.getElementById("confirmModal").classList.add("open");
  document.getElementById("confirmOkBtn").focus();
}
function closeConfirm() {
  _pendingConfirmFn = null;
  document.getElementById("confirmModal").classList.remove("open");
}
document.getElementById("confirmOkBtn").addEventListener("click", () => {
  const fn = _pendingConfirmFn;
  closeConfirm();
  if (typeof fn === "function") fn();
});

function showView(id, btn) {
  document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
  document.querySelectorAll(".navbtn").forEach(b => b.classList.remove("active"));
  const el = document.getElementById("view-" + id);
  if (el) el.classList.add("active");
  if (btn) {
    btn.classList.add("active");
    document.getElementById("viewTitle").textContent = btn.firstElementChild.textContent;
  }
}
function showViewById(id) {
  const btn = document.querySelector(`.navbtn[data-view="${id}"]`);
  showView(id, btn);
}

window.__AERO_PERF_MODE = "historical";
window.__AERO_ERR_CAT = "all";
window.__AERO_LAST = null;
window.__AERO_VC_DIRTY = false;
window.__AERO_BR_DIRTY = false;
window.__AERO_CMD_LOCAL = [];
window.__AERO_CMD_IDX = -1;

function syncVoiceConfigForm(d) {
  if (window.__AERO_VC_DIRTY) return;
  const micSel = document.getElementById("vcMic");
  const provSel = document.getElementById("vcSttProv");
  const langSel = document.getElementById("vcSttLang");
  const mic = d.mic || {};
  const rawReqMic = String(mic.requested || "").trim();
  const reqMic = ["", "default", "system", "auto"].includes(rawReqMic.toLowerCase()) ? "" : rawReqMic;
  const list = Array.isArray(d.available_mics) ? d.available_mics : [];
  if (micSel) {
    const seen = new Set([""]);
    let opts = `<option value="">OS Default Microphone</option>`;
    for (const dev of list) {
      const name = String(dev.name || "");
      if (!name || seen.has(name.toLowerCase())) continue;
      seen.add(name.toLowerCase());
      const meta = [dev.host, dev.rate ? `${dev.rate}Hz` : "", dev.channels ? `${dev.channels}ch` : ""].filter(Boolean).join(" · ");
      opts += `<option value="${esc(name)}">${esc(name)}${meta ? ` (${esc(meta)})` : ""}</option>`;
    }
    if (reqMic && !seen.has(reqMic.toLowerCase())) {
      opts += `<option value="${esc(reqMic)}">${esc(reqMic)} (saved · offline)</option>`;
    }
    micSel.innerHTML = opts;
    micSel.value = reqMic;
  }
  const vs = d.voice_settings || {};
  if (provSel && vs.stt_provider) provSel.value = String(vs.stt_provider);
  if (langSel && vs.stt_language) langSel.value = String(vs.stt_language);
}

async function saveVoiceConfig(ev) {
  if (ev) ev.preventDefault();
  const micSel = document.getElementById("vcMic");
  const provSel = document.getElementById("vcSttProv");
  const langSel = document.getElementById("vcSttLang");
  const msgEl = document.getElementById("vcMsg");
  const payload = {
    device: micSel ? micSel.value : "",
    stt_provider: provSel ? provSel.value : "auto",
    stt_language: langSel ? langSel.value : "auto",
  };
  if (msgEl) msgEl.textContent = "Saving voice settings...";
  try {
    const r = await api("/api/voice/config", "POST", payload);
    window.__AERO_VC_DIRTY = false;
    if (msgEl) {
      msgEl.textContent = r.message || "Saved.";
      msgEl.style.color = r.restart_required ? "var(--warn)" : "var(--ok)";
    }
    setMsg(r.message || "Voice settings saved", r.restart_required ? "err" : "ok");
    refresh(true);
  } catch (e) {
    if (msgEl) { msgEl.textContent = "Error: " + e.message; msgEl.style.color = "var(--err)"; }
    setMsg("Error: " + e.message, "err");
  }
  return false;
}

function syncBrainConfigForm(prov) {
  if (window.__AERO_BR_DIRTY) return;
  const p = prov || {};
  const m = p.models || {};
  const modeEl = document.getElementById("brMode");
  if (modeEl && p.mode) modeEl.value = String(p.mode);
  const gEl = document.getElementById("brGroq");
  if (gEl && m.groq != null) gEl.value = String(m.groq);
  const gmEl = document.getElementById("brGemini");
  if (gmEl && m.gemini != null) gmEl.value = String(m.gemini);
  const orEl = document.getElementById("brOpenRouter");
  if (orEl && m.openrouter != null) orEl.value = String(m.openrouter);
  const oaiEl = document.getElementById("brOpenAI");
  if (oaiEl && m.openai != null) oaiEl.value = String(m.openai);
  const olEl = document.getElementById("brOllama");
  if (olEl && m.ollama != null) olEl.value = String(m.ollama);
}

async function saveBrainConfig(ev) {
  if (ev) ev.preventDefault();
  const msgEl = document.getElementById("brMsg");
  const payload = {
    mode: (document.getElementById("brMode") || {}).value || "auto",
    groq_model: ((document.getElementById("brGroq") || {}).value || "").trim(),
    gemini_model: ((document.getElementById("brGemini") || {}).value || "").trim(),
    openrouter_model: ((document.getElementById("brOpenRouter") || {}).value || "").trim(),
    openai_model: ((document.getElementById("brOpenAI") || {}).value || "").trim(),
    ollama_model: ((document.getElementById("brOllama") || {}).value || "").trim(),
  };
  if (msgEl) msgEl.textContent = "Saving AI settings...";
  try {
    const r = await api("/api/brain/config", "POST", payload);
    window.__AERO_BR_DIRTY = false;
    if (msgEl) { msgEl.textContent = r.message || "Saved."; msgEl.style.color = "var(--ok)"; }
    setMsg(r.message || "AI settings saved", "ok");
    refresh(true);
  } catch (e) {
    if (msgEl) { msgEl.textContent = "Error: " + e.message; msgEl.style.color = "var(--err)"; }
    setMsg("Error: " + e.message, "err");
  }
  return false;
}

function renderKeyStatusRow(prov) {
  const row = document.getElementById("keyStatusRow");
  if (!row) return;
  const kc = (prov || {}).keys_configured || {};
  const labels = [["groq","Groq"],["gemini","Gemini"],["openrouter","OpenRouter"],["openai","OpenAI"]];
  row.innerHTML = labels.map(([k,lbl]) => {
    const on = Boolean(kc[k]);
    return `<span class="pill ${on?"ok":""}">${esc(lbl)}: ${on?"Connected":"Not set"}</span>`;
  }).join("");
}

async function saveApiKey(ev) {
  if (ev) ev.preventDefault();
  const provEl = document.getElementById("keyProv");
  const valEl = document.getElementById("keyVal");
  const msgEl = document.getElementById("keyMsg");
  const provider = (provEl || {}).value || "groq";
  const apiKey = ((valEl || {}).value || "").trim();
  if (!apiKey) {
    if (msgEl) { msgEl.textContent = "Paste an API key first."; msgEl.style.color = "var(--warn)"; }
    return false;
  }
  if (msgEl) { msgEl.textContent = `Connecting ${provider}...`; msgEl.style.color = "var(--mut)"; }
  try {
    const r = await api("/api/brain/keys", "POST", {provider, api_key: apiKey});
    if (msgEl) { msgEl.textContent = r.message || "Key saved."; msgEl.style.color = "var(--ok)"; }
    setMsg(r.message || "API key connected", "ok");
    refresh(true);
  } catch (e) {
    if (msgEl) { msgEl.textContent = "Error: " + e.message; msgEl.style.color = "var(--err)"; }
    setMsg("Error: " + e.message, "err");
  } finally {
    if (valEl) valEl.value = "";
  }
  return false;
}

function confirmRemoveApiKey() {
  const provider = (document.getElementById("keyProv") || {}).value || "groq";
  confirmAction(
    "Remove API Key",
    `Remove saved ${provider} API key from ~/.aero/.env?`,
    () => removeApiKey(provider)
  );
}

async function removeApiKey(provider) {
  const msgEl = document.getElementById("keyMsg");
  try {
    const r = await api("/api/brain/keys/remove", "POST", {provider});
    if (msgEl) { msgEl.textContent = r.message || "Removed."; msgEl.style.color = "var(--ok)"; }
    setMsg(r.message || "API key removed", "ok");
    refresh(true);
  } catch (e) {
    if (msgEl) { msgEl.textContent = "Error: " + e.message; msgEl.style.color = "var(--err)"; }
    setMsg("Error: " + e.message, "err");
  }
}

async function clearBrainCooldowns() {
  const msgEl = document.getElementById("brMsg");
  try {
    const r = await api("/api/brain/cooldowns/clear", "POST", {});
    if (msgEl) { msgEl.textContent = r.message || "Cooldowns cleared."; msgEl.style.color = "var(--ok)"; }
    setMsg(r.message || "Cooldowns cleared", "ok");
    refresh(true);
  } catch (e) {
    if (msgEl) { msgEl.textContent = "Error: " + e.message; msgEl.style.color = "var(--err)"; }
    setMsg("Error: " + e.message, "err");
  }
}

function setPerfMode(mode) {
  window.__AERO_PERF_MODE = mode;
  document.getElementById("perfBtnHist").classList.toggle("active", mode === "historical");
  document.getElementById("perfBtnSess").classList.toggle("active", mode === "session");
  if (window.__AERO_LAST) renderVoicePerf(window.__AERO_LAST.voice_perf || {});
}
function setErrCat(cat) {
  window.__AERO_ERR_CAT = cat;
  if (window.__AERO_LAST) renderErrors(window.__AERO_LAST.errors || [], window.__AERO_LAST.command_history || []);
}
function runRecovery(action) {
  if (!action) return;
  if (action.startsWith("switch_view:")) showViewById(action.split(":")[1]);
  else if (action === "focus_cmd") { showViewById("home"); const i = document.getElementById("cmdInput"); if (i) i.focus(); }
  else if (action === "unload_ollama") confirmAction("Unload Ollama Model", "Unload loaded local model from RAM/VRAM?", unloadOllama);
}

function makeSparkSvg(values, color, minV=null, maxV=null) {
  const pts = (values || []).filter(v => typeof v === "number" && Number.isFinite(v));
  if (pts.length < 2) return `<svg viewBox="0 0 180 44" aria-hidden="true"><line x1="0" y1="36" x2="180" y2="36" stroke="rgba(148,163,184,.25)" stroke-dasharray="3 3"/></svg>`;
  const lo = minV !== null ? minV : Math.min(...pts);
  const hi = maxV !== null ? maxV : Math.max(...pts);
  const span = Math.max(1, hi - lo);
  const coords = pts.map((v, i) => {
    const x = (i / (pts.length - 1)) * 180;
    const y = 40 - ((v - lo) / span) * 34;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
  return `<svg viewBox="0 0 180 44" aria-hidden="true"><polyline fill="none" stroke="${color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" points="${coords}"/></svg>`;
}
function renderTrends(targetId, trends, snap) {
  const el = document.getElementById(targetId);
  if (!el) return;
  const rows = trends || [];
  const ramPct = snap.ram_used_pct != null ? `${snap.ram_used_pct}%` : "—";
  const commit = snap.commit_avail_mb != null ? `${snap.commit_avail_mb} MB free` : "—";
  const vram = snap.vram_free_mb != null ? `${snap.vram_free_mb} MB free` : "N/A";
  const cpu = (snap.pressure || {}).cpu_pct != null ? `${Math.round(snap.pressure.cpu_pct)}%` : "—";
  el.innerHTML =
    `<div class="spark-box"><div class="kv" style="padding:0;border:none"><span>RAM Used</span><span class="mono">${esc(ramPct)}</span></div>${makeSparkSvg(rows.map(x=>x.ram_used_pct), "#67E8F9", 0, 100)}</div>` +
    `<div class="spark-box"><div class="kv" style="padding:0;border:none"><span>Commit Free</span><span class="mono">${esc(commit)}</span></div>${makeSparkSvg(rows.map(x=>x.commit_avail_mb), "#34D399")}</div>` +
    `<div class="spark-box"><div class="kv" style="padding:0;border:none"><span>VRAM Free</span><span class="mono">${esc(vram)}</span></div>${makeSparkSvg(rows.map(x=>x.vram_free_mb), "#818CF8")}</div>` +
    `<div class="spark-box"><div class="kv" style="padding:0;border:none"><span>CPU</span><span class="mono">${esc(cpu)}</span></div>${makeSparkSvg(rows.map(x=>x.cpu_pct), "#FBBF24", 0, 100)}</div>`;
}

function renderVoiceHealth(vh) {
  const el = document.getElementById("voiceHealthGrid");
  if (!el) return;
  const connPill = vh.fallback_active
    ? `<span class="pill warn" title="Saved mic unavailable — using fallback">FALLBACK ACTIVE</span>`
    : (vh.connection_state === "connected" ? `<span class="pill ok">CONNECTED</span>` : `<span class="pill">UNKNOWN</span>`);
  const dbfs = vh.audio_level_dbfs != null ? `${vh.audio_level_dbfs.toFixed(1)} dBFS` : "No live meter";
  const lastWake = vh.last_wake_ts ? `${fmtTime(vh.last_wake_ts)} (${vh.last_wake_ms||0}ms · ${vh.last_wake_source||"wake"})` : "No wake logged yet";
  el.innerHTML =
    `<div class="metric-grid">` +
      `<div class="stat"><div class="stat-k">Standby</div><div class="stat-v" style="font-size:15px">${vh.standby_running?"ON":"OFF"}</div><div class="stat-s">${esc(vh.state_label||"")}</div></div>` +
      `<div class="stat"><div class="stat-k">Wake Engine</div><div class="stat-v" style="font-size:15px">${esc(vh.wake_engine||"legacy")}</div><div class="stat-s">${esc(vh.wake_state||"stopped")}</div></div>` +
      `<div class="stat"><div class="stat-k">Audio Level</div><div class="stat-v" style="font-size:15px">${esc(dbfs)}</div><div class="stat-s">${vh.audio_level_dbfs!=null?"Live":"Idle (not published)"}</div></div>` +
      `<div class="stat"><div class="stat-k">STT Provider</div><div class="stat-v" style="font-size:15px">${esc(vh.stt_provider||"—")}</div><div class="stat-s">Last logged turn</div></div>` +
    `</div>` +
    `<div style="margin-top:12px">` +
      kv("Active Microphone", vh.device || "default") +
      kv("Requested Mic", vh.requested_mic || "default") +
      `<div class="kv"><span>Connection State</span><span>${connPill}</span></div>` +
      kv("Sample Rate / Channels", `${vh.samplerate||0} Hz · ${vh.channels!=null?(vh.channels+" ch"):"ch N/A"} (${vh.hostapi||"—"})`) +
      kv("Last Wake Detection (Historical)", lastWake) +
    `</div>`;
}

function renderVoicePerf(vp) {
  const mode = window.__AERO_PERF_MODE || "historical";
  const src = (vp && vp[mode]) || {};
  const meta = document.getElementById("perfMeta");
  if (meta) {
    const lm = vp && vp.last_measurement_ts ? ` · last ${fmtTime(vp.last_measurement_ts)}` : "";
    meta.textContent = `${mode === "session" ? "SESSION" : "HIST"} · n=${src.count || 0}${lm}`;
  }
  const el = document.getElementById("voicePerfTable");
  if (!el) return;
  if (!src.count) {
    el.innerHTML = `<div class="empty">${mode === "session" ? "No voice turns recorded in this session yet. Switch to Historical to view prior runs." : "No latency records in utterances.jsonl yet."}</div>`;
    return;
  }
  const stages = [
    ["Wake Detection", src.wake_det_p50_ms, src.wake_det_p95_ms, "Wake phrase end → triggered"],
    ["VAD Endpointing", src.vad_p50_ms, src.vad_p95_ms, "Silence hang-over wait"],
    ["STT Transcription", src.stt_p50_ms, src.stt_p95_ms, "Audio → transcript"],
    ["Routing", src.route_p50_ms, src.route_p95_ms, "Intent classification"],
    ["Execution", src.exec_p50_ms, src.exec_p95_ms, "Action dispatch"],
    ["Verification", src.verify_p50_ms, src.verify_p95_ms, "Postcondition check"],
    ["First TTS Audio", src.tts_first_p50_ms, src.tts_first_p95_ms, "Reply → first audio"],
    ["Total Response", src.total_p50_ms, src.total_p95_ms, "End-to-end turn"],
  ];
  el.innerHTML = `<div class="tbl-wrap"><table><tr><th>Stage</th><th class="num">p50 (ms)</th><th class="num">p95 (ms)</th><th>Meaning</th></tr>` +
    stages.map(([n,p50,p95,m]) => `<tr><td>${esc(n)}</td><td class="num">${p50||0}</td><td class="num">${p95||0}</td><td class="empty">${esc(m)}</td></tr>`).join("") +
    `</table></div>`;
}

function renderActiveMission(missions) {
  const el = document.getElementById("activeMissionCard");
  if (!el) return;
  const active = (missions || []).find(m => !["COMPLETED","CANCELLED"].includes(m.status)) || (missions || [])[0];
  if (!active) {
    el.innerHTML = `<div class="empty">No missions in queue. Run <code>aero task "&lt;goal&gt;"</code> to launch a verified multi-step task.</div>`;
    return;
  }
  const total = Math.max(1, Number(active.total_steps || 0));
  const done = Number(active.completed_steps || 0);
  const pct = active.total_steps ? Math.min(100, Math.round((done / total) * 100)) : 0;
  const stCls = active.status === "COMPLETED" ? "ok" : (["FAILED","CANCELLED"].includes(active.status) ? "err" : "warn");
  const perm = Number(active.pending_approvals || 0) > 0 ? "Waiting Approval" : "Authorized / Policy OK";
  el.innerHTML =
    `<div class="row" style="justify-content:space-between;margin-bottom:6px"><b style="font-size:13.5px">${esc(active.goal||active.task_id)}</b><span class="pill ${stCls}">${esc(active.status)}</span></div>` +
    `<div class="progress" aria-label="Mission progress ${pct}%"><div style="width:${pct}%"></div></div>` +
    kv("Current Step", active.current_step_id || "—") +
    kv("Progress", `${done} / ${active.total_steps||0} done · ${(active.pending_steps_list||[]).length} remaining`) +
    kv("Permission / Verify", `${perm} · ${active.verification_status||"0/0"}`) +
    `<div class="row" style="margin-top:10px">` +
      `<button onclick="missionAct('${esc(active.task_id)}','pause')">Pause</button>` +
      `<button onclick="missionAct('${esc(active.task_id)}','resume')">Resume</button>` +
      `<button class="ok" onclick="missionAct('${esc(active.task_id)}','approve')">Approve Step</button>` +
      `<button class="err" onclick="confirmAction('Stop Mission','Cancel mission ${esc(active.task_id)}?',()=>missionAct('${esc(active.task_id)}','cancel'))">Stop</button>` +
    `</div>`;
}

function renderErrors(errors, cmdHistory) {
  const errBadge = document.getElementById("errBadge");
  if (errBadge) {
    errBadge.textContent = String((errors || []).length);
    errBadge.style.display = (errors || []).length > 0 ? "inline-block" : "none";
  }
  const homeAlerts = document.getElementById("homeAlerts");
  if (homeAlerts) {
    const top = (errors || []).slice(0, 3);
    homeAlerts.innerHTML = top.length
      ? top.map(e => `<div class="err-item ${esc(e.severity)}"><div style="min-width:0;flex:1"><div class="row" style="margin-bottom:3px"><span class="pill ${e.severity==='danger'?'err':'warn'}">${esc(e.category.replace(/_/g,' '))}</span><span class="empty">${fmtTime(e.ts)}</span></div><div>${esc(e.summary)}</div></div><button onclick="runRecovery('${esc(e.recovery_action)}')">${esc(e.recovery_label)}</button></div>`).join("")
      : `<div class="empty">All systems healthy — zero actionable alerts.</div>`;
  }
  const filtEl = document.getElementById("errFilters");
  const listEl = document.getElementById("errorList");
  const cats = ["all", "stt_failure", "unrecognized_utterance", "llm_api_error", "resource_pressure", "window_focus_failure", "verification_failure", "permission_denial"];
  if (filtEl) {
    filtEl.innerHTML = cats.map(c => `<button class="${window.__AERO_ERR_CAT===c?'pri':''}" onclick="setErrCat('${c}')">${esc(c.replace(/_/g," "))}</button>`).join("");
  }
  if (listEl) {
    const rows = (errors || []).filter(e => window.__AERO_ERR_CAT === "all" || e.category === window.__AERO_ERR_CAT);
    listEl.innerHTML = rows.length
      ? rows.map(e => `<div class="err-item ${esc(e.severity)}"><div style="min-width:0;flex:1"><div class="row" style="margin-bottom:4px"><span class="pill ${e.severity==='danger'?'err':'warn'}">${esc(e.category.replace(/_/g," "))}</span><span class="pill">${esc(e.source)}</span><span class="empty">${fmtTime(e.ts)}</span></div><div><b>${esc(e.summary)}</b></div><div class="err-hint">${esc(e.recovery_hint)}</div></div><button onclick="runRecovery('${esc(e.recovery_action)}')">${esc(e.recovery_label)}</button></div>`).join("")
      : `<div class="empty">No errors in this category.</div>`;
  }
  const chEl = document.getElementById("cmdHistoryOnly");
  if (chEl) {
    chEl.innerHTML = (cmdHistory || []).length
      ? `<div class="tbl-wrap"><table><tr><th>Time</th><th>Command</th><th>Status</th><th>STT</th></tr>${cmdHistory.map(h => `<tr><td class="mono" style="text-align:left">${fmtTime(h.ts)}</td><td>${esc(h.text)}</td><td><span class="pill ${h.ok?'ok':'warn'}">${esc(h.status)}</span></td><td class="mono" style="text-align:left">${esc(h.stt_provider||"—")}</td></tr>`).join("")}</table></div>`
      : `<div class="empty">No non-greeting commands logged yet.</div>`;
  }
}

function renderVisionAndProviders(vis, prov, ol) {
  const vTag = document.getElementById("visionTag");
  const vEl = document.getElementById("visionCard");
  if (vTag) {
    vTag.textContent = vis.is_live ? "LIVE" : "OFF";
    vTag.className = "tag " + (vis.is_live ? "live" : "off");
  }
  if (vEl) {
    vEl.innerHTML =
      kv("Capture State", vis.is_live ? vis.capture_state.toUpperCase() : "STOPPED (not capturing)") +
      kv("Foreground App", vis.foreground_app || "—") +
      kv("Selected Window", vis.selected_window || "—") +
      kv("Native / Perception FPS", vis.is_live ? `${vis.capture_fps} / ${vis.perception_fps!=null?vis.perception_fps:"—"}` : "0.0 / —") +
      kv("ChangeGate Suppression", vis.suppression_ratio != null ? `${vis.suppression_ratio}%` : "N/A") +
      kv("Frame Age / Dropped", `${vis.frame_age_ms!=null?(vis.frame_age_ms+" ms"):"N/A"} · ${vis.dropped_frames||0} dropped`) +
      `<div class="kv"><span>Cloud Sharing</span><span class="pill ${vis.cloud_sharing?'warn':'ok'}">${vis.cloud_sharing?("ON · "+esc(vis.egress_provider||"cloud")):"LOCAL ONLY (OFF)"}</span></div>`;
  }
  const pEl = document.getElementById("providerDiag");
  renderKeyStatusRow(prov);
  if (pEl) {
    const cds = Object.entries(prov.cooldowns || {}).map(([k,v]) => `${k}: ${Math.round(v)}s`).join(", ") || "none";
    const loaded = (prov.ollama_loaded || []).join(", ") || "none";
    pEl.innerHTML =
      kv("Primary Provider / Model", `${prov.primary_provider||"none"} · ${prov.primary_model||"—"}`) +
      kv("Actual Active Provider", `${prov.active_provider||"none"} · ${prov.active_model||"—"}`) +
      kv("Fallback Chain", (prov.chain || []).join(" → ") || "none") +
      kv("Cooldowns", cds) +
      kv("Last LLM p50 / 429 Hits", `${prov.last_request_latency_ms||0} ms · ${prov.rate_limit_hits||0} rate-limit events`) +
      kv("Ollama Service", prov.ollama_ok ? `ONLINE (loaded: ${loaded})` : `OFFLINE (${prov.ollama_reason||"unreachable"})`) +
      (prov.last_error ? kv("Last Error", prov.last_error) : "");
  }
}

async function voiceCtrl(act) {
  setMsg(act === "start" ? "Starting voice standby..." : "Stopping voice standby...");
  try {
    const r = await api(`/api/voice/${act}`, "POST", {});
    setMsg(r.message || r.error || act, r.ok ? "ok" : "err");
    refresh(true);
  } catch (e) { setMsg("Error: " + e.message, "err"); }
}
function _fmtCmdTime(dt) {
  const s = String(dt || "").trim();
  const m24 = s.match(/(\\d{1,2}:\\d{2}:\\d{2})/);
  if (m24) {
    const t = m24[1];
    if (/\\bPM\\b/i.test(s)) {
      const p = t.split(":").map(Number);
      if (p[0] < 12) p[0] += 12;
      return p.map(v => String(v).padStart(2, "0")).join(":");
    }
    if (/\\bAM\\b/i.test(s)) {
      const p = t.split(":").map(Number);
      if (p[0] === 12) p[0] = 0;
      return p.map(v => String(v).padStart(2, "0")).join(":");
    }
    return t.split(":").map(v => String(v).padStart(2, "0")).join(":");
  }
  return s;
}
function _cmdHistItems() {
  const remote = ((window.__AERO_HIST || {}).chat || []).filter(c => c.source === "quick_cmd");
  const seen = new Set();
  const seenText = new Set();
  const out = [];
  for (const x of remote) {
    const ts = _fmtCmdTime(x.dt);
    const k = `${ts}|${x.utterance || ""}|${x.reply || ""}`;
    if (seen.has(k)) continue;
    seen.add(k);
    seenText.add(`${x.utterance || ""}|${x.reply || ""}`);
  }
  seen.clear();
  for (const x of window.__AERO_CMD_LOCAL) {
    const tk = `${x.utterance || ""}|${x.reply || ""}`;
    if (seenText.has(tk)) continue;
    const ts = _fmtCmdTime(x.dt);
    const k = `${ts}|${tk}`;
    if (seen.has(k)) continue;
    seen.add(k);
    out.push({...x, _ts: ts});
    if (out.length >= 8) break;
  }
  for (const x of remote) {
    const ts = _fmtCmdTime(x.dt);
    const k = `${ts}|${x.utterance || ""}|${x.reply || ""}`;
    if (seen.has(k)) continue;
    seen.add(k);
    out.push({...x, _ts: ts});
    if (out.length >= 8) break;
  }
  return out;
}
function renderCmdHistory() {
  const el = document.getElementById("cmdHist");
  if (!el) return;
  const items = _cmdHistItems();
  el.innerHTML = items.length
    ? items.map((c, idx) => {
        const _st = String(c.status || "").toLowerCase();
        const _isWarn = _st === "partial" || _st === "needs_input" || _st === "paused";
        const stCls = c.dry_run ? "warn" : (c.ok ? "ok" : (_isWarn ? "warn" : "err"));
        const badge = c.dry_run ? "PREVIEW" : (c.ok ? "OK" : (_st === "partial" ? "PARTIAL" : (_st === "needs_input" ? "NEEDS INPUT" : (_st === "paused" ? "PAUSED" : "ERR"))));
        const ts = c._ts || _fmtCmdTime(c.dt);
        const rawRep = String(c.reply || "").replace(/\\s+/g, " ").trim();
        const shortRep = rawRep.length > 140 ? rawRep.slice(0, 140) + "…" : rawRep;
        const _ns = (_isWarn && c.next_step) ? ` · Next: ${String(c.next_step).slice(0, 100)}` : "";
        return `<div class="cmd-item"><div style="min-width:0;overflow-wrap:anywhere"><span class="pill ${stCls}" style="margin-right:6px">${badge}</span><b>${esc(c.utterance||"")}</b>${shortRep?` <span class="empty">→ ${esc(shortRep)}</span>`:""}${_ns?`<div class="err-hint">${esc(_ns)}</div>`:""}</div><span class="row" style="flex:none"><span class="empty">${esc(ts)}</span><button type="button" onclick="useCmd(${idx})">Reuse</button></span></div>`;
      }).join("")
    : "";
}
function useCmd(idx) {
  const items = _cmdHistItems();
  const inp = document.getElementById("cmdInput");
  if (inp && items[idx]) { inp.value = items[idx].utterance || ""; inp.focus(); }
}
function cmdInputKey(ev) {
  const items = _cmdHistItems();
  if (!items.length || (ev.key !== "ArrowUp" && ev.key !== "ArrowDown")) return;
  ev.preventDefault();
  if (ev.key === "ArrowUp") window.__AERO_CMD_IDX = Math.min(items.length - 1, window.__AERO_CMD_IDX + 1);
  else window.__AERO_CMD_IDX = Math.max(-1, window.__AERO_CMD_IDX - 1);
  ev.target.value = window.__AERO_CMD_IDX >= 0 ? (items[window.__AERO_CMD_IDX].utterance || "") : "";
}
async function runCmd(ev, dryRun) {
  if (ev) ev.preventDefault();
  const inp = document.getElementById("cmdInput");
  const out = document.getElementById("cmdOut");
  const command = (inp.value || "").trim();
  if (!command) return false;
  out.style.display = "block";
  out.className = "mono";
  out.textContent = dryRun ? "Previewing..." : "Running...";
  try {
    const r = await api("/api/command", "POST", {command, dry_run: !!dryRun});
    const text = (r.dry_run ? "[Preview] " : "") + (r.message || r.plan || (r.ok ? "Done" : "Failed"));
    out.className = "mono " + (r.ok ? "ok" : "err");
    out.textContent = text;
    window.__AERO_CMD_LOCAL.unshift({dt: new Date().toTimeString().slice(0, 8), utterance: command, reply: text, ok: Boolean(r.ok), status: r.status || "", next_step: r.next_step || "", dry_run: Boolean(r.dry_run)});
    window.__AERO_CMD_IDX = -1;
    renderCmdHistory();
    const _rSt = String(r.status || "").toLowerCase();
    const _stMsg = r.ok ? "Command complete" : (_rSt === "partial" ? "Partial — check next step" : (_rSt === "needs_input" ? "Needs your input" : "Command needs attention"));
    setMsg(_stMsg, r.ok ? "ok" : ((_rSt === "partial" || _rSt === "needs_input" || _rSt === "paused") ? "warn" : "err"));
    if (!dryRun && r.ok) inp.value = "";
    if (!dryRun) refresh();
  } catch (e) {
    out.className = "mono err";
    out.textContent = "Error: " + e.message;
    setMsg("Error: " + e.message, "err");
  }
  return false;
}
async function openBar() {
  try { const r = await api("/api/bar/open", "POST", {}); setMsg(r.message || r.error || "Bar opened"); }
  catch (e) { setMsg("Error: " + e.message, "err"); }
}
async function shutdownApp() {
  try {
    const r = await api("/api/app/shutdown", "POST", {});
    setMsg(r.message || "Closing...");
    setTimeout(() => window.close(), 350);
  } catch (e) { setMsg("Error: " + e.message, "err"); }
}

async function refresh(force=false) {
  try {
    const d = await api(force ? "/api/status?force=1" : "/api/status");
    window.__AERO_LAST = d;
    const r = d.resources || {}, ol = d.ollama || {}, br = d.brain || {}, mic = d.mic || {}, lat = d.voice_latency || {}, vs = d.voice_state || {};
    const pr = r.pressure || {};
    const pLvl = String(pr.level || "normal").toLowerCase();
    const pp = document.getElementById("pressurePill");
    if (pp) {
      pp.textContent = `Host: ${pLvl.toUpperCase()}`;
      pp.className = "pill " + (pLvl === "critical" ? "err" : (pLvl === "constrained" ? "warn" : "ok"));
    }
    const on = Boolean(vs.running || vs.standby_running);
    const vh = d.voice_health || {};
    const vw = d.voice_worker || {};
    const wState = String(vw.worker_state || (on ? "PAUSED" : "STOPPED")).toUpperCase();
    const micSt = String(vw.mic_status || "UNKNOWN").toUpperCase();
    const dashSt = String(d.dashboard_state || "CONNECTED").toUpperCase();
    const liveMic = (on && vh.device) ? vh.device : (mic.device || "default");
    const wsKey = String(vh.wake_state || vs.wake_state || "").toLowerCase();
    const heroText = wState === "STOPPED"
      ? "Voice Standby OFF"
      : (wState === "ERROR"
          ? `Voice Worker ERROR (${vw.reason || "check mic/worker"})`
          : (wState === "STARTING"
              ? "Voice Worker Starting..."
              : (wState === "LISTENING"
                  ? "Listening (active turn)"
                  : (vs.label || "Voice Standby Paused"))));
    document.getElementById("voiceDot").className = "dot" + (wState === "LISTENING" ? " on" : "");
    const vp = document.getElementById("voicePill");
    vp.textContent = `Voice: ${wState}`;
    vp.className = "pill " + (wState === "LISTENING" ? "ok" : (wState === "ERROR" ? "err" : (wState === "PAUSED" || wState === "STARTING" ? "warn" : "")));
    document.getElementById("heroState").textContent = heroText;
    const hTag = document.getElementById("heroTag");
    if (hTag) {
      hTag.textContent = `VOICE: ${wState}`;
      hTag.className = "tag " + (wState === "LISTENING" ? "live" : (wState === "ERROR" ? "err" : (wState === "PAUSED" || wState === "STARTING" ? "warn" : "off")));
      hTag.title = `Worker state derived from lifecycle/heartbeat (${vw.reason || wState})`;
    }
    const dTag = document.getElementById("dashTag");
    if (dTag) {
      dTag.textContent = `DASH: ${dashSt}`;
      dTag.className = "tag " + (dashSt === "CONNECTED" ? "live" : (dashSt === "STALE" ? "warn" : "err"));
    }
    const mTag = document.getElementById("micTag");
    if (mTag) {
      mTag.textContent = `MIC: ${micSt}`;
      mTag.className = "tag " + (micSt === "AVAILABLE" ? "live" : (micSt === "UNAVAILABLE" ? "err" : "off"));
    }
    document.getElementById("heroSub").textContent = `Mic: ${liveMic} · Say "Hey Aero" or press Ctrl+Alt+Space anytime.`;
    const aprLen = (d.approvals || []).length;
    const badge = document.getElementById("aprBadge");
    badge.textContent = String(aprLen);
    badge.style.display = aprLen > 0 ? "inline-block" : "none";

    document.getElementById("res").innerHTML =
      kv("Summary", r.summary || "—") +
      kv("Pressure", `${pLvl.toUpperCase()}${(pr.reasons||[]).length ? " ("+pr.reasons.join(", ")+")" : ""}`) +
      kv("Ollama", ol.ok ? ("loaded: " + ((ol.loaded||[]).map(m=>m.name).join(", ") || "none")) : ("offline ("+(ol.reason||"")+")")) +
      kv("Active Model Procs", (pr.active_model_procs||[]).map(p=>`${p.name} (${p.rss_mb}MB)`).join(", ") || "none");
    document.getElementById("resourceSummary").innerHTML = document.getElementById("res").innerHTML;
    renderTrends("homeTrends", r.trends || [], r);
    renderTrends("systemTrends", r.trends || [], r);

    const cds = Object.entries(br.cooldowns||{}).map(([k,v])=>`${k}: ${Math.round(v)}s`).join(", ") || "none";
    document.getElementById("brain").innerHTML =
      kv("Status", br.summary || "—") + kv("Mode", br.mode || "auto") +
      kv("Chain", (br.chain||[]).join(" → ")) + kv("Cooldowns", cds);
    document.getElementById("voice").innerHTML =
      kv("Mic", `${mic.device || "default"} (${mic.hostapi || "—"} ${mic.samplerate||0}Hz${mic.channels!=null?(", "+mic.channels+"ch"):""})`) +
      kv("STT p50 / p95", `${lat.stt_p50_ms||0} / ${lat.stt_p95_ms||0} ms`) +
      kv("Total p50 / p95", `${lat.total_p50_ms||0} / ${lat.total_p95_ms||0} ms (n=${lat.count||0})`) +
      kv("Calendar / Jobs", `events=${d.calendar_upcoming||0} | jobs=${(d.jobs||{}).total||0} (due=${(d.jobs||{}).due_followups||0})`);

    renderVoiceHealth(d.voice_health || {device: mic.device, standby_running: on, state_label: vs.label});
    syncVoiceConfigForm(d);
    renderVoicePerf(d.voice_perf || {historical: lat, session: {count: 0}});
    const vdBox = document.getElementById("voiceDiagSummary");
    if (vdBox) {
      const vd = d.voice_diagnostics || {};
      const lb = vd.language_breakdown || {};
      const fmtLang = (k) => lb[k] ? `${lb[k].failures}/${lb[k].total} fail (${lb[k].failure_rate_pct}%)` : "—";
      vdBox.innerHTML =
        kv("Bottleneck Stage (last 100)", vd.bottleneck_stage ? `${esc(vd.bottleneck_stage)} (p95=${esc(vd.bottleneck_p95_ms)} ms)` : "Insufficient latency samples") +
        kv("Language Failure Rate", `EN: ${fmtLang("english")} · HI: ${fmtLang("hindi")} · Hinglish: ${fmtLang("hinglish")}`) +
        (vd.recommendation ? kv("Hint", esc(vd.recommendation)) : "");
    }
    const sbBox = document.getElementById("supervisorBudgetBox");
    if (sbBox) {
      const sp = d.supervisor || {};
      const rb = d.resource_budget || {};
      const lim = rb.limits || {};
      const act = rb.active || {};
      const roleKeys = Object.keys(sp.roles || {});
      sbBox.innerHTML =
        kv("Supervisor Health", sp.healthy === false ? `DEGRADED (orphans=${(sp.orphans||[]).length}, stale=${(sp.stale||[]).length})` : `HEALTHY (${roleKeys.length} tracked roles)`) +
        kv("Tracked Roles", roleKeys.length ? roleKeys.map(k => `${esc(k)}:${esc((sp.roles[k]||{}).status||"?")}`).join(" · ") : "none registered yet") +
        kv("Shared Budget Leases", `level=${esc(rb.pressure_level||"—")} · model=${esc(act.local_model||0)}/${esc(lim.local_model||0)} · capture=${esc(act.capture_perception||0)}/${esc(lim.capture_perception||0)} · mission=${esc(act.mission_worker||0)}/${esc(lim.mission_worker||0)}`);
    }
    renderActiveMission(d.missions || []);
    renderErrors(d.errors || [], d.command_history || []);
    renderVisionAndProviders(d.vision || {is_live: false}, d.providers || {}, ol);
    syncBrainConfigForm(d.providers || {});

    const procs = (r.gpu_processes && r.gpu_processes.processes) || [];
    document.getElementById("gpu").innerHTML = procs.length
      ? `<table><tr><th>PID</th><th>Dedicated MB</th><th>Shared MB</th><th>LUID</th></tr>${procs.map(p=>`<tr><td class="mono" style="text-align:left">${esc(p.pid)}</td><td>${esc(p.dedicated_mb)}</td><td>${esc(p.shared_mb)}</td><td class="mono" style="text-align:left">${esc(p.luid)}</td></tr>`).join("")}</table>`
      : `<div class="empty">PDH GPU counters unavailable or idle.</div>`;

    const apps = d.approvals || [];
    document.getElementById("approvals").innerHTML = apps.length
      ? apps.map(a => {
          const rc = String(a.risk_class || "critical");
          const rcCls = (rc === "critical" || rc === "high_risk") ? "err" : (rc === "medium_risk" ? "warn" : "ok");
          const safeChk = a.safe_batch_eligible ? `<input type="checkbox" class="apr-safe-chk" value="${esc(a.id)}" aria-label="Select safe step ${esc(a.id)}">` : "";
          const egress = a.data_leaves_machine ? `<span class="pill err">DATA LEAVES PC</span>` : `<span class="pill ok">LOCAL</span>`;
          const rev = a.reversible ? `<span class="pill ok">Reversible</span>` : `<span class="pill err">Irreversible</span>`;
          const expTag = a.expired ? `<span class="pill err">EXPIRED</span>` : "";
          const shaShort = a.canonical_sha256 ? String(a.canonical_sha256).slice(0, 12) : "—";
          return `<div class="apr-card ${esc(rc)}">`
            + `<div class="row" style="justify-content:space-between;margin-bottom:4px">`
            + `<span class="row">${safeChk}<span class="pill ${rcCls}">${esc(rc.replace(/_/g," ").toUpperCase())}</span>${egress}${rev}${expTag}<span class="mono" style="text-align:left">${esc(a.id)}</span></span>`
            + `<span class="empty">hash:${esc(shaShort)} · ${esc(a.source||"local")}</span></div>`
            + `<div><b>${esc(a.exact_operation || a.summary)}</b> · <span class="empty">target: ${esc(a.target||"desktop")}</span></div>`
            + `<div class="err-hint">Reason: ${esc(a.approval_reason || a.summary)}</div>`
            + `<div class="row" style="margin-top:8px">`
            + `<button class="ok" ${a.expired?'disabled':''} onclick="decide('${esc(a.id)}','approve','${esc(a.canonical_sha256||'')}')">Approve Once</button>`
            + `<button class="err" onclick="decide('${esc(a.id)}','deny')">Reject</button>`
            + `<button ${a.expired?'disabled':''} onclick="editApprovalPrompt('${esc(a.id)}')">Edit Action</button>`
            + `</div></div>`;
        }).join("")
      : `<div class="empty">No pending approvals.</div>`;
    renderAutonomy(d.autonomy || {}, d.resources || {});
    renderCognitive(d.cognitive || {}, d.learning_queue || []);
    renderHandoff(d.gemini_handoff || {});

    const m = d.mcp || {};
    document.getElementById("mcp").innerHTML =
      kv("Totals", `${m.total||0} total (${m.healthy||0} healthy, ${m.degraded||0} degraded, ${m.disabled||0} disabled)`) +
      (m.servers||[]).slice(0,8).map(s=>`<div class="kv"><span class="mono" style="text-align:left">${esc(s.name)}</span><span class="pill ${s.status==='healthy'?'ok':(s.status==='error'?'err':'warn')}">${esc(s.status)}</span></div>`).join("");

    const ms = d.missions || [];
    document.getElementById("missions").innerHTML = ms.length
      ? `<table><tr><th>ID</th><th>Goal</th><th>Status</th><th>App / Step</th><th>Verify / Prov</th><th>Errors / Rec</th><th>Controls</th></tr>${ms.map(x=>{
          const finished = ["COMPLETED","CANCELLED"].includes(x.status);
          const vTotal = Number(x.total_steps || 0);
          const vOk = Number(x.verified_steps || 0);
          const dryN = Number(x.dry_run_steps || 0);
          const isDryAll = x.status === "COMPLETED" && vTotal > 0 && dryN === vTotal;
          const stLbl = isDryAll ? "DRY RUN" : (x.status === "PARTIAL" ? `PARTIAL (${x.completed_steps||0}/${vTotal})` : (x.status === "COMPLETED" && vTotal > 0 && vOk < vTotal ? "UNVERIFIED" : x.status));
          const stCls = stLbl === "COMPLETED" ? "ok" : ((isDryAll || stLbl === "UNVERIFIED") ? "warn" : ((finished || x.status === "FAILED") ? "err" : "warn"));
          const waitApr = Number(x.pending_approvals || 0) > 0;
          const isPaused = x.status === "PAUSED";
          const canPause = !finished && x.status !== "FAILED" && !isPaused && x.status !== "WAITING_APPROVAL";
          const canResume = isPaused;
          const finTip = finished ? "Mission already finished" : "";
          const aprTip = finished ? "Mission already finished" : (waitApr ? "Approve pending step" : "No steps awaiting approval");
          return `<tr><td class="mono" style="text-align:left">${esc(x.task_id)}</td><td>${esc(x.goal)}</td><td><span class="pill ${stCls}">${esc(stLbl)}</span></td><td class="mono" style="text-align:left">${esc(x.current_app||'-')} · ${esc(x.current_step_id||'-')} · done:[${esc((x.completed_steps_list||[]).join(','))}] pend:[${esc((x.pending_steps_list||[]).join(','))}]</td><td class="mono" style="text-align:left">${esc(x.verification_status||'0/0')} · ${esc(x.current_provider||'-')}</td><td class="mono" style="text-align:left">${esc(x.error||'none')} (rec=${x.recovery_count||0})</td><td class="row"><button ${canPause?'':'disabled'} title="${finTip||'Mission is not running'}" onclick="missionAct('${esc(x.task_id)}','pause')">Pause</button><button ${canResume?'':'disabled'} title="${finTip||'Mission is not paused'}" onclick="missionAct('${esc(x.task_id)}','resume')">Resume</button><button class="ok" ${(finished||!waitApr)?'disabled':''} title="${aprTip}" onclick="missionAct('${esc(x.task_id)}','approve')">Approve</button><button class="err" ${finished?'disabled':''} title="${finTip}" onclick="confirmAction('Cancel Mission','Cancel mission ${esc(x.task_id)}?',()=>missionAct('${esc(x.task_id)}','cancel'))">Cancel</button></td></tr>`;
        }).join("")}</table>`
      : `<div class="empty">No Aero 3.0 missions yet (run 'aero task \"&lt;goal&gt;\"').</div>`;

    const arts = d.artifacts || [];
    document.getElementById("artifacts").innerHTML = arts.length
      ? `<table><tr><th>ID</th><th>Mission</th><th>Kind</th><th>Title / Source</th><th>Parents</th><th>Status</th></tr>${arts.map(a=>`<tr><td class="mono" style="text-align:left">${esc(a.artifact_id)}</td><td class="mono" style="text-align:left">${esc(a.task_id)}</td><td><span class="pill">${esc(a.kind)}</span></td><td>${esc(a.title)} <span class="mono">(${esc(a.source_app)})</span></td><td class="mono" style="text-align:left">${esc((a.parents||[]).join(',')||'-')}</td><td><span class="pill ${a.verified?'ok':'err'}">${a.verified?'verified':'unverified'}</span></td></tr>`).join("")}</table>`
      : `<div class="empty">No artifacts registered yet.</div>`;

    const cr = d.credentials || {};
    const cbs = cr.bindings || [];
    const afOn = Boolean(cr.auto_fill_enabled);
    document.getElementById("creds").innerHTML =
      `<div class="row" style="margin-bottom:8px"><span class="pill ${cr.available?'ok':'err'}">Vault: ${cr.available?'ready':'unavailable'}</span><span class="pill ${afOn?'warn':'ok'}">Auto-fill: ${afOn?'ON':'OFF'}</span><span class="pill">Entries: ${esc(cr.vault_entry_count||0)}</span><button class="${afOn?'err':'ok'}" onclick="credToggle('${afOn?'disable':'enable'}')">${afOn?'Disable All Auto-Fill':'Enable Auto-Fill'}</button></div>` +
      (cbs.length
        ? `<table><tr><th>ID</th><th>Target</th><th>Origin / Exe</th><th>Stored</th><th>Remember</th><th>Risk</th><th>Controls</th></tr>${cbs.map(b=>`<tr><td class="mono" style="text-align:left">${esc(b.binding_id)}</td><td>${esc(b.display_name)} (${esc(b.target_kind)})</td><td class="mono" style="text-align:left">${esc(b.exact_origin||b.exe_path||'-')}</td><td>${b.vault_stored?'yes':'no'}</td><td><span class="pill ${b.remember_authorized&&!b.disabled?'warn':'ok'}">${b.disabled?'revoked':(b.remember_authorized?'active':'off')}</span></td><td>${esc(b.risk_tier)}</td><td class="row"><button onclick="credAct('${esc(b.binding_id)}','revoke')">Revoke</button><button class="err" onclick="confirmAction('Remove Credential','Delete stored vault credential for ${esc(b.display_name)}?',()=>credAct('${esc(b.binding_id)}','delete'))">Remove</button></td></tr>`).join("")}</table>`
        : `<div class="empty">No authorized credentials stored. Secrets are never shown here.</div>`);

    const aa = d.autoapply || {};
    const ap = aa.policy || {};
    const am = aa.metrics || {};
    const ad = am.daily_report || {};
    const aw = am.weekly_report || {};
    const aStatus = ap.enabled ? (ap.paused ? "PAUSED" : (ap.standing_auth_enabled ? "ACTIVE" : "ENABLED (AUTH OFF)")) : "DISABLED";
    const aPill = ap.enabled && !ap.paused && ap.standing_auth_enabled ? "ok" : (ap.paused ? "warn" : "err");
    document.getElementById("autoapply").innerHTML =
      `<div class="row" style="margin-bottom:8px">` +
        `<span class="pill ${aPill}">${esc(aStatus)}</span>` +
        `<span class="pill">Sent today: ${esc(am.submitted_today||0)}/${esc(ap.max_daily_applications||10)}</span>` +
        `<button class="ok" onclick="aaAct('resume')">Resume</button>` +
        `<button onclick="aaAct('pause')">Pause</button>` +
        `<button class="err" onclick="confirmAction('Disable AutoApply','Immediately disable AutoApply?',()=>aaAct('disable'))">Disable Immediately</button>` +
        `<button onclick="aaDryRun()">Dry-Run Cycle</button>` +
      `</div>` +
      `<table><tr><th>Discovered</th><th>Shortlisted</th><th>Prepared</th><th>Submitted</th><th>Delivered / Confirmed</th><th>Recruiter Emails</th><th>Failed</th><th>Interviews</th></tr>` +
      `<tr><td>${esc(am.jobs_discovered||0)}</td><td>${esc(am.jobs_shortlisted||0)}</td><td>${esc(am.applications_prepared||0)}</td><td>${esc(am.applications_submitted||0)}</td><td>${esc(am.applications_delivered||0)} / ${esc(am.applications_confirmed||0)}</td><td>${esc(am.recruiter_emails_sent||0)}</td><td>${esc(am.failed_applications||0)}</td><td>${esc(am.interview_invitations||0)}</td></tr></table>` +
      `<div class="row" style="margin:8px 0;font-size:12px;color:var(--mut)">` +
        `<span><b>Daily (${esc(ad.day||'-')}):</b> disc=${esc(ad.discovered||0)}, prep=${esc(ad.prepared||0)}, sub=${esc(ad.submitted||0)}, email=${esc(ad.recruiter_emails_sent||0)}, fail=${esc(ad.failed||0)}, int=${esc(ad.interviews||0)}</span>` +
        `<span><b>Weekly (7d):</b> disc=${esc(aw.discovered||0)}, prep=${esc(aw.prepared||0)}, sub=${esc(aw.submitted||0)}, email=${esc(aw.recruiter_emails_sent||0)}, fail=${esc(aw.failed||0)}, int=${esc(aw.interviews||0)}</span>` +
      `</div>` +
      `<form onsubmit="return saveAaPolicy(event)" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:6px;margin-top:8px;font-size:12px">` +
        `<label><input id="aa_en" type="checkbox" ${ap.enabled?'checked':''}> Enabled</label>` +
        `<label><input id="aa_sa" type="checkbox" ${ap.standing_auth_enabled?'checked':''}> One-Time Standing Auth</label>` +
        `<label><input id="aa_reloc" type="checkbox" ${ap.relocation_allowed?'checked':''}> Relocation Allowed</label>` +
        `<label>Min Score <input id="aa_score" type="number" min="0" max="100" value="${esc(ap.min_match_score??65)}" style="width:70px"></label>` +
        `<label>Max Daily <input id="aa_maxd" type="number" min="1" max="100" value="${esc(ap.max_daily_applications??10)}" style="width:70px"></label>` +
        `<label>Min Salary INR/mo <input id="aa_smin" type="number" min="0" value="${esc(ap.min_monthly_salary_inr??0)}" style="width:95px"></label>` +
        `<label>Max Salary INR/mo <input id="aa_smax" type="number" min="0" value="${esc(ap.max_monthly_salary_inr??0)}" style="width:95px"></label>` +
        `<label>Max Exp Yrs <input id="aa_emax" type="number" step="0.5" min="0" max="30" value="${esc(ap.max_exp_years??2)}" style="width:70px"></label>` +
        `<label style="grid-column:span 2">Locations <input id="aa_locs" value="${esc((ap.locations||[]).join(', '))}" placeholder="City A, City B" style="width:100%"></label>` +
        `<label style="grid-column:span 2">Job Profiles <input id="aa_profs" value="${esc((ap.job_profiles||[]).join(', '))}" style="width:100%"></label>` +
        `<label style="grid-column:span 2">Allowed Channels <input id="aa_chans" value="${esc((ap.allowed_channels||[]).join(', '))}" style="width:100%"></label>` +
        `<label style="grid-column:span 2">Allowed Portal Domains <input id="aa_doms" value="${esc((ap.allowed_domains||[]).join(', '))}" placeholder="careers.example.com" style="width:100%"></label>` +
        `<label style="grid-column:span 2">Excluded Companies <input id="aa_excc" value="${esc((ap.excluded_companies||[]).join(', '))}" style="width:100%"></label>` +
        `<label style="grid-column:span 2">Excluded Job Types <input id="aa_exct" value="${esc((ap.excluded_job_types||[]).join(', '))}" style="width:100%"></label>` +
        `<div style="grid-column:1/-1" class="row"><button type="submit" class="ok">Save AutoApply Policy</button><span class="empty">Scam rejection &amp; verified-facts-only are permanently locked ON. LinkedIn/Indeed/Naukri bots stay blocked.</span></div>` +
      `</form>`;

    const fails = d.recent_failures || [];
    document.getElementById("fails").innerHTML = fails.length
      ? fails.map(f=>`<div class="kv"><span class="mono" style="text-align:left">${esc(f.action)}</span><span class="mono">${esc(String(f.detail||"").slice(0,70))}</span></div>`).join("")
      : `<div class="empty">No recent failures.</div>`;
    window.__AERO_HIST = {chat: d.chat_history || [], episodes: d.episodes || []};
    renderHistory();
    renderCmdHistory();
    setMsg("Updated " + new Date().toLocaleTimeString());
    window.__AERO_LAST_OK_MS = Date.now();
  } catch (e) {
    const ageS = window.__AERO_LAST_OK_MS ? ((Date.now() - window.__AERO_LAST_OK_MS) / 1000) : 999;
    const dTag = document.getElementById("dashTag");
    if (dTag) {
      dTag.textContent = ageS > 15 ? "DASH: DISCONNECTED" : "DASH: STALE";
      dTag.className = "tag " + (ageS > 15 ? "err" : "warn");
    }
    const hTag = document.getElementById("heroTag");
    if (hTag && hTag.classList.contains("live")) {
      hTag.textContent = "VOICE: STALE";
      hTag.className = "tag warn";
    }
    const vd = document.getElementById("voiceDot");
    if (vd) vd.className = "dot";
    setMsg("Error: " + e.message, "err");
  }
}
function renderHistory() {
  const src = window.__AERO_HIST || {chat: [], episodes: []};
  const q = ((document.getElementById("histSearch") || {}).value || "").trim().toLowerCase();
  const hit = (parts) => !q || parts.some(p => String(p || "").toLowerCase().includes(q));
  const chats = (src.chat || []).filter(c => hit([c.utterance, c.normalized_text, c.reply, c.app, c.status, c.routed_label, c.provider]));
  const eps = (src.episodes || []).filter(e => hit([e.command, e.outcome, e.app]));
  const cnt = document.getElementById("histCount");
  if (cnt) cnt.textContent = `${chats.length} turns`;
  const chEl = document.getElementById("chatHistory");
  if (chEl) {
    chEl.innerHTML = chats.length
      ? chats.map(c => {
          const stCls = c.ok ? "ok" : (/clarify|wait/i.test(c.status||"") ? "warn" : "err");
          const lats = [];
          if (c.stt_ms != null) lats.push(`stt ${c.stt_ms}ms`);
          if (c.route_ms != null) lats.push(`route ${c.route_ms}ms`);
          if (c.exec_ms != null) lats.push(`exec ${c.exec_ms}ms`);
          const norm = (c.normalized_text && c.normalized_text.toLowerCase() !== (c.utterance||"").toLowerCase()) ? ` <span class="empty">(${esc(c.normalized_text)})</span>` : "";
          const replyHtml = c.reply
            ? `<div style="margin-top:4px;color:var(--fg)"><b>Aero:</b> ${esc(c.reply)}</div>`
            : (c.routed_label ? `<div style="margin-top:4px" class="empty">Action: ${esc(c.routed_label)}</div>` : "");
          return `<div style="border:1px solid var(--line);background:var(--surface-2);border-radius:10px;padding:9px 11px;margin-bottom:7px">`
            + `<div class="row" style="justify-content:space-between;margin-bottom:4px">`
            + `<span class="row"><span class="pill ${stCls}">${esc(c.status||"")}</span>${c.provider?`<span class="pill">${esc(c.provider)}</span>`:""}${c.app?`<span class="pill">${esc(c.app)}</span>`:""}</span>`
            + `<span class="empty">${esc(c.dt||"")}${lats.length?` · ${esc(lats.join(" · "))}`:""}</span></div>`
            + `<div><b>You:</b> ${esc(c.utterance||"(empty)")}${norm}</div>${replyHtml}</div>`;
        }).join("")
      : `<div class="empty">${q ? "No matching chat history." : "No chat or voice history logged yet."}</div>`;
  }
  const epEl = document.getElementById("episodesList");
  if (epEl) {
    epEl.innerHTML = eps.length
      ? `<div class="tbl-wrap"><table><tr><th>Command</th><th>Outcome</th><th>App</th></tr>${eps.map(e => `<tr><td>${esc(e.command)}</td><td>${esc(e.outcome)}</td><td><span class="pill">${esc(e.app||"-")}</span></td></tr>`).join("")}</table></div>`
      : `<div class="empty">${q ? "No matching episodes." : "No saved command episodes yet."}</div>`;
  }
}
function renderAutonomy(au, resSnap) {
  const mode = String(au.effective_mode || "review");
  const shortLbl = String(au.effective_short || mode.toUpperCase());
  const mp = document.getElementById("modePill");
  if (mp) {
    mp.textContent = `MODE: ${shortLbl}`;
    mp.className = "pill " + (mode === "safe" ? "ok" : (mode === "turbo" ? "warn" : (mode === "auto" ? "sec" : "acc")));
  }
  const sp = document.getElementById("safetyScopePill");
  if (sp) sp.textContent = `Default: ${au.default_mode||"review"} · Session: ${au.session_mode||mode}${au.task_mode?(" · Task: "+au.task_mode):""}`;
  const chk = document.getElementById("extraConfirmToggle");
  if (chk) chk.checked = au.extra_confirm_prompts !== false;
  const defs = [
    ["safe", "Safe Mode", "Read-only auto; approves every state-changing action with preview."],
    ["review", "Request Review", "Read-only auto; pauses at meaningful decision checkpoints."],
    ["auto", "Auto Mode", "Low-risk local reversible auto; gates medium/high/critical."],
    ["turbo", "Turbo Mode", "Resource-aware parallel read-only & batching. Never bypasses approvals."],
  ];
  const mc = document.getElementById("modeCards");
  if (mc) {
    mc.innerHTML = defs.map(([k, title, desc]) =>
      `<button type="button" class="mode-card ${k} ${mode===k?'active':''}" onclick="switchMode('${k}', false)">`
      + `<div class="row" style="justify-content:space-between;width:100%"><b style="color:var(--fg)">${esc(title)}</b>${mode===k?'<span class="pill ok">ACTIVE</span>':''}</div>`
      + `<span class="empty" style="text-align:left">${esc(desc)}</span></button>`
    ).join("");
  }
  const tc = au.turbo_concurrency || {};
  const sg = document.getElementById("safetyStatusGrid");
  if (sg) {
    sg.innerHTML =
      kv("Current Effective Mode", `${au.effective_label || mode} (${mode})`) +
      kv("Pending Approvals / Mission", `${au.pending_approvals || 0} pending · Mission: ${au.active_mission_status || "IDLE"}`) +
      kv("Turbo Resource Scaling", `level=${tc.level||"normal"} · effective_workers=${tc.max_readonly_workers||1} · batch=${tc.batch_enabled?"ON":"OFF"}`) +
      kv("Turbo Throttle Reason", esc(tc.reason || "resources_normal")) +
      kv("Recovery Condition", esc(tc.recovery_condition || "Free RAM/commit headroom to scale up.")) +
      kv("RAM / Commit Free", `${(resSnap||{}).ram_avail_mb||0} MB / ${(resSnap||{}).commit_avail_mb||0} MB`);
  }
  const inv = document.getElementById("mandatoryInvList");
  if (inv) {
    inv.innerHTML = (au.mandatory_invariants || []).map(x => `<div class="inv-item">✓ ${esc(x)}</div>`).join("");
  }
  const lb = document.getElementById("lastBlockedBox");
  if (lb) {
    const b = au.last_blocked;
    lb.innerHTML = b
      ? `<div class="err-item danger"><div style="min-width:0;flex:1"><div class="row"><span class="pill err">${esc(b.risk_class||"blocked")}</span><span class="pill">${esc(b.mode||"")}</span><span class="empty">${fmtTime(b.ts)}</span></div><div><b>${esc(b.action||"")}</b></div><div class="err-hint">${esc(b.reason||"")}</div></div></div>`
      : `<div class="empty">No blocked actions recorded this session.</div>`;
  }
  const mh = document.getElementById("modeHistoryList");
  if (mh) {
    const rows = au.history || [];
    mh.innerHTML = rows.length
      ? `<table><tr><th>Time</th><th>Change</th><th>Scope</th><th>Actor</th></tr>${rows.slice(0,8).map(h=>`<tr><td class="mono" style="text-align:left">${fmtTime(h.ts)}</td><td>${esc(h.from)} → <b>${esc(h.to)}</b></td><td>${esc(h.scope)}</td><td>${esc(h.actor)}</td></tr>`).join("")}</table>`
      : `<div class="empty">No mode transitions yet.</div>`;
  }
}
async function switchMode(mode, confirmed) {
  const scope = (document.getElementById("modeScope") || {}).value || "session";
  try {
    const r = await api("/api/autonomy/mode", "POST", {mode, scope, confirm_relaxed: Boolean(confirmed)});
    if (r.needs_confirmation) {
      confirmAction("Confirm Mode Relaxation", r.message || `Switch to ${mode}?`, () => switchMode(mode, true));
      return;
    }
    setMsg(r.message || `Mode -> ${mode}`, "ok");
    refresh(true);
  } catch (e) { setMsg("Error: " + e.message, "err"); }
}
async function toggleExtraConfirm(checked) {
  try {
    const r = await api("/api/autonomy/guardrails", "POST", {extra_confirm_prompts: Boolean(checked)});
    setMsg(r.message || "Updated guardrails preference", "ok");
    refresh(true);
  } catch (e) { setMsg("Error: " + e.message, "err"); }
}
async function approveSelectedSafe() {
  const ids = Array.from(document.querySelectorAll(".apr-safe-chk:checked")).map(el => el.value);
  if (!ids.length) { setMsg("Select one or more safe approval checkboxes first.", "warn"); return; }
  try {
    const r = await api("/api/approvals/approve-safe", "POST", {ids});
    setMsg(r.message || "Approved safe steps", "ok");
    refresh(true);
  } catch (e) { setMsg("Error: " + e.message, "err"); }
}
async function editApprovalPrompt(id) {
  const raw = window.prompt("Enter updated action JSON (approval stays pending and hash resets):", "");
  if (!raw) return;
  try {
    const parsed = JSON.parse(raw);
    const r = await api(`/api/approvals/${encodeURIComponent(id)}/edit`, "POST", {action: parsed});
    setMsg(r.message || "Updated approval action.", "ok");
    refresh(true);
  } catch (e) { setMsg("Error: " + e.message, "err"); }
}
function renderHandoff(hf) {
  const pill = document.getElementById("handoffStatePill");
  const st = String(hf.state || "IDLE").toUpperCase();
  if (pill) {
    pill.textContent = st;
    pill.className = "pill " + (st === "RESPONSE_RECEIVED" ? "ok" : (st === "FAILED" || st === "UNKNOWN" ? "err" : (st === "AWAITING_SEND_APPROVAL" ? "warn" : "")));
  }
  const el = document.getElementById("handoffPanel");
  if (!el) return;
  el.innerHTML =
    kv("Provider / Browser", `${esc(hf.provider || "Gemini")} · ${hf.browser_connected ? "CDP CONNECTED" : "CDP OFFLINE (clipboard fallback)"}`) +
    kv("Destination", esc(hf.destination || "https://gemini.google.com/app")) +
    kv("Prompt Inserted / Verified", `${hf.prompt_inserted ? "YES" : "NO"} / ${hf.prompt_verified ? "VERIFIED" : "NO"}`) +
    kv("Prompt Preview", esc(hf.prompt_preview || "—") + (hf.prompt_chars ? ` (${hf.prompt_chars} chars · #${esc(hf.prompt_fingerprint || "")})` : "")) +
    kv("Approval / Send Status", `${esc(hf.approval_status || "none")}${hf.approval_expires_in_s ? ` (${hf.approval_expires_in_s}s left)` : ""} · ${esc(hf.send_status || "not_sent")}`) +
    kv("Response Status", esc(hf.response_status || "idle")) +
    kv("Response Viewer", esc(hf.response_text || "—")) +
    (hf.failure_reason ? kv("Failure / Recovery", `${esc(hf.failure_reason)} — ${esc(hf.recovery_hint || "")}`) : "");
}
async function handoffEdit() {
  const nxt = window.prompt("Updated Gemini prompt (invalidates prior approval token):", "");
  if (!nxt) return;
  try {
    const r = await api("/api/handoff/edit", "POST", {prompt: nxt});
    setMsg(r.ok ? "Prompt updated; fresh approval required." : (r.error || "Edit failed"), r.ok ? "ok" : "err");
    refresh(true);
  } catch (e) { setMsg("Error: " + e.message, "err"); }
}
async function handoffCancel() {
  try {
    await api("/api/handoff/cancel", "POST", {});
    setMsg("Gemini handoff cancelled.", "ok");
    refresh(true);
  } catch (e) { setMsg("Error: " + e.message, "err"); }
}
function renderCognitive(cog, q) {
  const mp = document.getElementById("cogModePill");
  const mode = String(cog.mode || "shadow");
  if (mp) {
    mp.textContent = mode.toUpperCase();
    mp.className = "pill " + (mode === "on" ? "ok" : (mode === "off" ? "" : "warn"));
  }
  const el = document.getElementById("cognitiveStatus");
  if (el) {
    const ld = cog.last_decision || null;
    const lr = cog.last_reflection || null;
    const lx = cog.last_execution || null;
    const ldis = cog.last_disagreement || null;
    const cs = cog.capability_summary || {};
    const mc = cog.missing_capabilities || [];
    const integrityLbl = ld ? (ld.integrity_ok === false ? `BLOCKED (${ld.integrity_reason || "integrity"})` : "OK") : "—";
    const verifyLbl = lx ? `${lx.verified === true ? "VERIFIED" : (lx.verified === false ? "FAILED" : "UNKNOWN")}` : (lr ? esc(lr.verdict) : "—");
    const vm = cs.verification_maturity || {};
    const pSkills = cs.priority_skills || [];
    const pTxt = pSkills.length
      ? pSkills.map(s => `${esc(s.name)}: ${esc(s.maturity)}${s.configured ? "" : " (unconfigured)"}`).join(" · ")
      : "—";
    el.innerHTML =
      kv("Status", cog.active ? `Active (${cog.trace_count || 0} traces)` : `Idle (${mode})`) +
      kv("Runtime Capabilities", cs.total ? `${cs.available_count}/${cs.total} available (${cs.unconfigured_count || 0} unconfigured, ${cs.restricted_count || 0} gated, ${cs.verified_e2e_count || 0} E2E verified)` : "—") +
      kv("Verification Maturity", cs.total ? `E2E=${vm.end_to_end_verified || 0} · Simulated=${vm.simulated_execution || 0} · Unverified=${vm.unverified || 0}` : "—") +
      kv("Priority Skills", pTxt) +
      kv("Unavailable / Missing", mc.length ? esc(mc.join(", ")) : "none") +
      kv("Interpreted Goal", ld ? esc(ld.interpreted_goal || "—") : "—") +
      kv("Selected Capability", ld ? `${esc(ld.selected_action)} (${esc(ld.confidence_band || "—")}${ld.confidence!=null?` · ${Math.round(ld.confidence*100)}%`:""})` : "—") +
      kv("Decision Summary", ld ? esc(ld.selection_reason_summary || "—") : "—") +
      kv("Intent Integrity", esc(integrityLbl)) +
      kv("Risk & Permissions", ld ? `${esc(ld.risk_level || "—")} · ${esc(ld.permissions_required || "—")}${ld.requires_approval ? " · APPROVAL REQ" : ""}` : "—") +
      kv("Router Disagreement", ldis ? `${esc(ldis.router_action || "none")} vs ${esc(ldis.cognitive_action || "—")} (${esc(ldis.reason || "diff")})` : "none recorded") +
      kv("Final Verification", `${verifyLbl} · ${Number(cog.pending_learning_count || q.length || 0)} pending lessons`);
  }
  const lq = document.getElementById("learningQueue");
  if (lq) {
    lq.innerHTML = (q && q.length)
      ? q.map(it => `<div class="kv"><span><span class="pill warn">${esc(it.kind)}</span> <span class="mono">${esc(it.item_id)}</span> ${esc(it.summary)}</span><span class="row">${it.kind==='alias'?`<button onclick="checkLearning('${esc(it.item_id)}')">Check</button><button onclick="editLearning('${esc(it.item_id)}')">Edit</button>`:''}<button onclick="decideLearning('${esc(it.item_id)}','defer')">Defer</button><button class="ok" onclick="decideLearning('${esc(it.item_id)}','approve')">Approve</button><button class="err" onclick="decideLearning('${esc(it.item_id)}','reject')">Reject</button></span></div>`).join("")
      : `<div class="empty">No pending learning proposals.</div>`;
  }
}
async function checkLearning(id) {
  try {
    const r = await api(`/api/learning/${encodeURIComponent(id)}/evaluate`, "POST", {});
    setMsg(`${id} -> ${r.recommendation || "checked"} (safety=${r.safety_ok}, conflicts=${(r.regression_conflicts||[]).length})`, r.safety_ok ? "ok" : "err");
  } catch (e) { setMsg("Error: " + e.message, "err"); }
}
async function editLearning(id) {
  const nxt = window.prompt(`Updated target command for ${id} (stays pending approval):`, "");
  if (!nxt) return;
  try {
    const r = await api(`/api/learning/${encodeURIComponent(id)}/edit`, "POST", {target_command: nxt});
    setMsg(r.message || `Updated ${id}.`, "ok");
    refresh(true);
  } catch (e) { setMsg("Error: " + e.message, "err"); }
}
async function decideLearning(id, dec) {
  try {
    const r = await api(`/api/learning/${encodeURIComponent(id)}/${dec}`, "POST", {});
    setMsg(r.message || `Learning ${id} ${dec}d.`, "ok");
    refresh(true);
  } catch (e) { setMsg("Error: " + e.message, "err"); }
}
async function decide(id, dec, expectedSha="") {
  try {
    const body = expectedSha ? {expected_sha256: expectedSha} : {};
    const r = await api(`/api/approvals/${encodeURIComponent(id)}/${dec}`, "POST", body);
    setMsg(r.message || dec, "ok");
    refresh();
  } catch (e) { setMsg("Error: " + e.message, "err"); }
}
async function missionAct(id, act) {
  try {
    const r = await api(`/api/missions/${encodeURIComponent(id)}/${act}`, "POST");
    if (r && r.ok === false) { setMsg("Error: " + (r.error || act + " failed"), "err"); return; }
    setMsg(`${id} -> ${r.status || act}`, "ok");
    refresh();
  } catch (e) { setMsg("Error: " + e.message, "err"); }
}
async function credAct(id, act) {
  try { const r = await api(`/api/credentials/${encodeURIComponent(id)}/${act}`, "POST"); setMsg(r.message || act); refresh(); }
  catch (e) { setMsg("Error: " + e.message, "err"); }
}
async function credToggle(act) {
  try { const r = await api(`/api/credentials/autofill/${act}`, "POST"); setMsg(`Auto-fill -> ${r.auto_fill_enabled ? 'ON' : 'OFF'}`); refresh(); }
  catch (e) { setMsg("Error: " + e.message, "err"); }
}
async function runReplay() {
  setMsg("Running offline replay...");
  try {
    const r = await api("/api/replay", "POST");
    document.getElementById("replayBox").style.display = "block";
    document.getElementById("replayOut").innerHTML =
      kv("Result", `${r.passed}/${r.total} passed | side_effects=${r.side_effects_attempted} | false_vision=${r.false_vision_count} | contamination=${r.contamination_count}`) +
      `<table><tr><th>Case</th><th>Category</th><th>Status</th><th>Detail</th></tr>${(r.cases||[]).map(c=>`<tr><td class="mono" style="text-align:left">${esc(c.id)}</td><td>${esc(c.category)}</td><td><span class="pill ${c.ok?'ok':'err'}">${esc(c.status)}</span></td><td>${esc(c.detail)}</td></tr>`).join("")}</table>`;
    setMsg("Replay done", "ok");
  } catch (e) { setMsg("Error: " + e.message, "err"); }
}
async function probeMcp() {
  setMsg("Probing MCP servers...");
  try { const r = await api("/api/mcp/probe", "POST"); setMsg(`MCP probe: ${r.healthy}/${r.total} healthy`, "ok"); refresh(true); }
  catch (e) { setMsg("Error: " + e.message, "err"); }
}
async function unloadOllama() {
  try { const r = await api("/api/ollama/unload", "POST"); setMsg(r.ok ? "Ollama model unloaded." : "Unload returned false.", r.ok ? "ok" : "err"); refresh(true); }
  catch (e) { setMsg("Error: " + e.message, "err"); }
}
async function aaAct(act) {
  try { const r = await api(`/api/autoapply/${act}`, "POST"); setMsg(r.message || `AutoApply ${act}`); refresh(); }
  catch (e) { setMsg("Error: " + e.message, "err"); }
}
async function aaDryRun() {
  try { const r = await api("/api/autoapply/run", "POST", {dry_run: true}); setMsg(`AutoApply dry-run: prepared=${(r.counts||{}).prepared||0}, blocked=${(r.counts||{}).blocked_policy||0}`); refresh(); }
  catch (e) { setMsg("Error: " + e.message, "err"); }
}
async function saveAaPolicy(ev) {
  ev.preventDefault();
  try {
    const payload = {
      enabled: document.getElementById("aa_en").checked,
      standing_auth_enabled: document.getElementById("aa_sa").checked,
      relocation_allowed: document.getElementById("aa_reloc").checked,
      min_match_score: Number(document.getElementById("aa_score").value),
      max_daily_applications: Number(document.getElementById("aa_maxd").value),
      min_monthly_salary_inr: Number(document.getElementById("aa_smin").value),
      max_monthly_salary_inr: Number(document.getElementById("aa_smax").value),
      max_exp_years: Number(document.getElementById("aa_emax").value),
      locations: document.getElementById("aa_locs").value,
      job_profiles: document.getElementById("aa_profs").value,
      allowed_channels: document.getElementById("aa_chans").value,
      allowed_domains: document.getElementById("aa_doms").value,
      excluded_companies: document.getElementById("aa_excc").value,
      excluded_job_types: document.getElementById("aa_exct").value,
    };
    const r = await api("/api/autoapply/policy", "POST", payload);
    setMsg(`Policy saved (hash=${r.policy_hash||'-'})`, "ok");
    refresh();
  } catch (e) { setMsg("Error: " + e.message, "err"); }
  return false;
}

document.addEventListener("keydown", (ev) => {
  const tag = (ev.target && ev.target.tagName || "").toLowerCase();
  if (ev.key === "Escape") { closeConfirm(); return; }
  if (tag === "input" || tag === "textarea") return;
  if (ev.altKey && ev.key >= "1" && ev.key <= "9") {
    const map = ["home","voice","errors","history","missions","vision","security","jobs","safety"];
    showViewById(map[Number(ev.key) - 1]);
    ev.preventDefault();
  } else if (!ev.ctrlKey && !ev.metaKey && !ev.altKey && (ev.key === "r" || ev.key === "R")) {
    refresh(true);
  }
});

refresh(false);
setInterval(() => { if (!document.hidden) refresh(false); }, 2500);
</script>
</body>
</html>
"""
