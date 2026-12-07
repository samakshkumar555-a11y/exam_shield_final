import asyncio
import json
import base64
import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import uvicorn

from vision_engine import VisionEngine

app = FastAPI(title="Vision-Guard Console")

DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Vision-Guard | Autonomous Edge Proctor Console</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;600;800&family=Orbitron:wght@500;700;900&display=swap" rel="stylesheet">
    <style>
        body { font-family: 'JetBrains Mono', monospace; }
        .font-cyber { font-family: 'Orbitron', sans-serif; }
        .glow-red { box-shadow: 0 0 30px rgba(239, 68, 68, 0.7); }
        .glow-amber { box-shadow: 0 0 25px rgba(245, 158, 11, 0.6); }
        .glow-cyan { box-shadow: 0 0 30px rgba(6, 182, 212, 0.5); }
        .scanlines {
            background: linear-gradient(rgba(18, 16, 16, 0) 50%, rgba(0, 0, 0, 0.35) 50%), linear-gradient(90deg, rgba(255, 0, 0, 0.03), rgba(0, 255, 0, 0.01), rgba(0, 255, 0, 0.03));
            background-size: 100% 3px, 4px 100%;
        }
        ::-webkit-scrollbar { width: 5px; }
        ::-webkit-scrollbar-track { background: #070d18; }
        ::-webkit-scrollbar-thumb { background: #155e75; border-radius: 4px; }
    </style>
</head>
<body class="bg-[#030712] text-slate-200 min-h-screen p-3 md:p-5 select-none overflow-x-hidden">
    <div class="max-w-[1780px] mx-auto space-y-4">
        
        <!-- Header -->
        <header class="flex flex-wrap justify-between items-center bg-[#070e1e]/90 border border-cyan-900/60 rounded-2xl p-4 shadow-2xl backdrop-blur-md">
            <div class="flex items-center space-x-4">
                <div class="w-12 h-12 rounded-xl bg-gradient-to-tr from-cyan-600 via-teal-400 to-emerald-400 p-[1.5px] flex items-center justify-center">
                    <div class="w-full h-full bg-[#050b17] rounded-xl flex items-center justify-center">
                        <svg class="w-6 h-6 text-cyan-400 animate-pulse" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M15 12a3 3 0 11-6 0 3 3 0 016 0z"/><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M2.458 12C3.732 7.943 7.523 5 12 5c4.478 0 8.268 2.943 9.542 7-1.274 4.057-5.064 7-9.542 7-4.477 0-8.268-2.943-9.542-7z"/></svg>
                    </div>
                </div>
                <div>
                    <div class="flex items-center space-x-2">
                        <h1 class="text-xl md:text-2xl font-black font-cyber tracking-widest text-transparent bg-clip-text bg-gradient-to-r from-cyan-400 via-teal-300 to-emerald-400">VISION-GUARD</h1>
                        <span class="px-2 py-0.5 text-[9px] rounded bg-cyan-950/80 border border-cyan-800 text-cyan-300 font-bold uppercase tracking-widest">v2.4-Edge</span>
                    </div>
                    <p class="text-[10px] uppercase tracking-[0.25em] text-slate-400">Autonomous Edge Proctor Console // solvePnP 3D Pipeline</p>
                </div>
            </div>

            <div class="flex items-center space-x-6 text-xs mt-3 sm:mt-0">
                <div class="hidden sm:flex flex-col text-right">
                    <span class="text-slate-500 text-[10px] tracking-wider uppercase">UTC Clock</span>
                    <span id="live-clock" class="text-slate-300 font-mono tracking-wider font-semibold">--:--:--</span>
                </div>
                <div class="flex items-center space-x-2 bg-slate-900/90 border border-slate-800 px-3.5 py-2 rounded-xl">
                    <span id="ping-dot" class="w-2.5 h-2.5 rounded-full bg-emerald-500 animate-ping"></span>
                    <span id="conn-status" class="text-emerald-400 font-bold text-xs uppercase tracking-wider font-mono">ONLINE</span>
                </div>
                <button id="audio-toggle-btn" onclick="toggleAudio()" class="px-3 py-2 bg-slate-900 hover:bg-slate-800 border border-slate-700 rounded-xl text-xs flex items-center space-x-1.5 transition">
                    <span id="audio-icon">🔔</span>
                    <span id="audio-text" class="text-[11px] text-slate-300 font-bold">ALARM ON</span>
                </button>
            </div>
        </header>

        <!-- Main Display Grid -->
        <div class="grid grid-cols-1 lg:grid-cols-12 gap-5">
            
            <!-- Left: Classroom Nodes Grid (3 cols) -->
            <div class="lg:col-span-3 space-y-3">
                <div class="bg-[#070e1e]/90 border border-cyan-950/70 rounded-2xl p-4 shadow-xl">
                    <div class="flex justify-between items-center mb-3">
                        <span class="text-xs uppercase tracking-widest text-slate-300 font-bold">Classroom Nodes</span>
                        <span class="text-[10px] text-cyan-400 font-mono">Desk Matrix</span>
                    </div>

                    <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-1 gap-2.5" id="desk-matrix">
                        <!-- Live Desk -->
                        <div onclick="selectDesk('DESK-04')" id="card-DESK-04" class="p-3 rounded-xl bg-cyan-950/40 border-2 border-cyan-500 cursor-pointer transition relative overflow-hidden">
                            <div class="flex justify-between items-center">
                                <span class="font-bold text-xs text-cyan-300">DESK-04 (PRIMARY LIVE)</span>
                                <span class="px-2 py-0.5 rounded text-[10px] font-bold bg-emerald-500/20 text-emerald-400 border border-emerald-500/40" id="badge-DESK-04">FOCUSED</span>
                            </div>
                            <div class="flex justify-between items-center mt-2 text-[11px] text-slate-400 font-mono">
                                <span>STU-042</span>
                                <span id="score-DESK-04" class="text-emerald-400 font-bold">100%</span>
                            </div>
                            <div class="w-full bg-slate-800 h-1.5 rounded-full mt-1.5 overflow-hidden">
                                <div id="bar-DESK-04" class="bg-emerald-400 h-full w-full transition-all duration-300"></div>
                            </div>
                        </div>

                        <!-- Standby Desks (Always 100% Clean) -->
                        <div onclick="selectDesk('DESK-01')" id="card-DESK-01" class="p-3 rounded-xl bg-slate-900/40 border border-slate-800/80 hover:border-cyan-800/60 cursor-pointer transition">
                            <div class="flex justify-between items-center">
                                <span class="font-bold text-xs text-slate-300">DESK-01 (NODE STANDBY)</span>
                                <span class="px-2 py-0.5 rounded text-[10px] font-bold bg-emerald-500/10 text-emerald-400">COMPLIANT</span>
                            </div>
                            <div class="flex justify-between items-center mt-2 text-[11px] text-slate-400 font-mono">
                                <span>STU-001</span>
                                <span class="text-emerald-400 font-bold">100%</span>
                            </div>
                            <div class="w-full bg-slate-800 h-1.5 rounded-full mt-1.5 overflow-hidden"><div class="bg-emerald-400 h-full w-full"></div></div>
                        </div>

                        <div onclick="selectDesk('DESK-02')" id="card-DESK-02" class="p-3 rounded-xl bg-slate-900/40 border border-slate-800/80 hover:border-cyan-800/60 cursor-pointer transition">
                            <div class="flex justify-between items-center">
                                <span class="font-bold text-xs text-slate-300">DESK-02 (NODE STANDBY)</span>
                                <span class="px-2 py-0.5 rounded text-[10px] font-bold bg-emerald-500/10 text-emerald-400">COMPLIANT</span>
                            </div>
                            <div class="flex justify-between items-center mt-2 text-[11px] text-slate-400 font-mono">
                                <span>STU-014</span>
                                <span class="text-emerald-400 font-bold">100%</span>
                            </div>
                            <div class="w-full bg-slate-800 h-1.5 rounded-full mt-1.5 overflow-hidden"><div class="bg-emerald-400 h-full w-full"></div></div>
                        </div>

                        <div onclick="selectDesk('DESK-03')" id="card-DESK-03" class="p-3 rounded-xl bg-slate-900/40 border border-slate-800/80 hover:border-cyan-800/60 cursor-pointer transition">
                            <div class="flex justify-between items-center">
                                <span class="font-bold text-xs text-slate-300">DESK-03 (NODE STANDBY)</span>
                                <span class="px-2 py-0.5 rounded text-[10px] font-bold bg-emerald-500/10 text-emerald-400">COMPLIANT</span>
                            </div>
                            <div class="flex justify-between items-center mt-2 text-[11px] text-slate-400 font-mono">
                                <span>STU-027</span>
                                <span class="text-emerald-400 font-bold">100%</span>
                            </div>
                            <div class="w-full bg-slate-800 h-1.5 rounded-full mt-1.5 overflow-hidden"><div class="bg-emerald-400 h-full w-full"></div></div>
                        </div>

                        <div onclick="selectDesk('DESK-05')" id="card-DESK-05" class="p-3 rounded-xl bg-slate-900/40 border border-slate-800/80 hover:border-cyan-800/60 cursor-pointer transition">
                            <div class="flex justify-between items-center">
                                <span class="font-bold text-xs text-slate-300">DESK-05 (NODE STANDBY)</span>
                                <span class="px-2 py-0.5 rounded text-[10px] font-bold bg-emerald-500/10 text-emerald-400">COMPLIANT</span>
                            </div>
                            <div class="flex justify-between items-center mt-2 text-[11px] text-slate-400 font-mono">
                                <span>STU-055</span>
                                <span class="text-emerald-400 font-bold">100%</span>
                            </div>
                            <div class="w-full bg-slate-800 h-1.5 rounded-full mt-1.5 overflow-hidden"><div class="bg-emerald-400 h-full w-full"></div></div>
                        </div>

                        <div onclick="selectDesk('DESK-06')" id="card-DESK-06" class="p-3 rounded-xl bg-slate-900/40 border border-slate-800/80 hover:border-cyan-800/60 cursor-pointer transition">
                            <div class="flex justify-between items-center">
                                <span class="font-bold text-xs text-slate-300">DESK-06 (NODE STANDBY)</span>
                                <span class="px-2 py-0.5 rounded text-[10px] font-bold bg-emerald-500/10 text-emerald-400">COMPLIANT</span>
                            </div>
                            <div class="flex justify-between items-center mt-2 text-[11px] text-slate-400 font-mono">
                                <span>STU-068</span>
                                <span class="text-emerald-400 font-bold">100%</span>
                            </div>
                            <div class="w-full bg-slate-800 h-1.5 rounded-full mt-1.5 overflow-hidden"><div class="bg-emerald-400 h-full w-full"></div></div>
                        </div>
                    </div>
                </div>

                <div class="bg-[#070e1e]/90 border border-cyan-950/70 rounded-2xl p-4 space-y-2">
                    <span class="text-[10px] uppercase tracking-widest text-slate-400 font-bold">Proctor Actions</span>
                    <div class="grid grid-cols-2 gap-2 text-xs">
                        <button onclick="issueManualWarning()" class="p-2 rounded-lg bg-amber-500/10 hover:bg-amber-500/20 border border-amber-500/40 text-amber-300 font-semibold transition">
                            ⚠️ Issue Warning
                        </button>
                        <button onclick="resetDeskScore()" class="p-2 rounded-lg bg-cyan-500/10 hover:bg-cyan-500/20 border border-cyan-500/40 text-cyan-300 font-semibold transition">
                            🔄 Reset Score
                        </button>
                    </div>
                </div>
            </div>

            <!-- Center: Video Viewport & Gauges (6 cols) -->
            <div class="lg:col-span-6 space-y-4">
                <div class="bg-[#070e1e]/90 border border-cyan-950/70 rounded-2xl p-4 relative shadow-2xl overflow-hidden scanlines">
                    <div class="flex justify-between items-center mb-3">
                        <div class="flex items-center space-x-3">
                            <span class="px-2.5 py-1 rounded bg-cyan-950 border border-cyan-700/80 text-xs text-cyan-300 font-bold font-mono tracking-wider" id="active-desk-banner">
                                STREAM // DESK-04 (PRIMARY LIVE)
                            </span>
                            <span class="text-[11px] text-slate-400 font-mono">LAPTOP WEBCAM</span>
                        </div>
                        <span class="text-xs font-mono text-emerald-400" id="fps-counter">-- FPS</span>
                    </div>

                    <div class="relative w-full aspect-[4/3] bg-black rounded-xl overflow-hidden border border-slate-800 flex items-center justify-center">
                        <img id="live-stream-img" class="w-full h-full object-contain" src="" alt="Awaiting Stream..." />
                        
                        <div id="standby-overlay" class="absolute inset-0 bg-[#050b17]/95 flex flex-col items-center justify-center space-y-3 hidden">
                            <div class="w-12 h-12 rounded-xl bg-emerald-500/10 border border-emerald-500/30 flex items-center justify-center text-emerald-400">
                                ✓
                            </div>
                            <span id="standby-desk-name" class="text-sm font-bold font-cyber text-slate-200">DESK-01</span>
                            <span class="text-xs font-mono text-emerald-400">NODE STANDBY // INTEGRITY 100%</span>
                            <p class="text-[10px] text-slate-500 max-w-xs text-center">Camera stream assigned to Primary Node (DESK-04). Click DESK-04 to return.</p>
                        </div>

                        <div id="loader-box" class="absolute flex flex-col items-center space-y-3 text-slate-400">
                            <div class="w-10 h-10 border-2 border-cyan-400 border-t-transparent rounded-full animate-spin"></div>
                            <span class="text-xs font-mono tracking-wider">Starting Laptop Webcam...</span>
                        </div>

                        <div id="hud-status" class="absolute top-4 left-4 px-4 py-1.5 rounded-lg text-xs font-black tracking-widest bg-emerald-500 text-black shadow-lg">
                            INITIALIZING
                        </div>
                    </div>
                </div>

                <!-- 4 Gauges -->
                <div class="grid grid-cols-2 sm:grid-cols-4 gap-3">
                    <div class="bg-[#070e1e]/90 border border-cyan-950/70 rounded-xl p-3.5">
                        <span class="text-[10px] text-slate-400 uppercase tracking-widest">Euler Yaw</span>
                        <div class="text-2xl font-black font-cyber text-cyan-400 mt-1" id="m-yaw">0.0°</div>
                        <div class="text-[9px] text-slate-500 mt-1 font-mono">Limit: ±22°</div>
                    </div>
                    <div class="bg-[#070e1e]/90 border border-cyan-950/70 rounded-xl p-3.5">
                        <span class="text-[10px] text-slate-400 uppercase tracking-widest">Euler Pitch</span>
                        <div class="text-2xl font-black font-cyber text-cyan-400 mt-1" id="m-pitch">0.0°</div>
                        <div class="text-[9px] text-slate-500 mt-1 font-mono">Writing: &lt; -8°</div>
                    </div>
                    <div class="bg-[#070e1e]/90 border border-cyan-950/70 rounded-xl p-3.5">
                        <span class="text-[10px] text-slate-400 uppercase tracking-widest">Desk Motion</span>
                        <div class="text-2xl font-black font-cyber text-emerald-400 mt-1" id="m-motion">0.0</div>
                        <div class="text-[9px] text-slate-500 mt-1 font-mono">Edge Presence</div>
                    </div>
                    <div class="bg-[#070e1e]/90 border border-cyan-950/70 rounded-xl p-3.5">
                        <span class="text-[10px] text-slate-400 uppercase tracking-widest">Pen Drops</span>
                        <div class="text-2xl font-black font-cyber text-amber-400 mt-1" id="m-drops">0/5</div>
                        <div class="text-[9px] text-slate-500 mt-1 font-mono">Grace Quota</div>
                    </div>
                </div>
            </div>

            <!-- Right: Radial Score & Incident Log (3 cols) -->
            <div class="lg:col-span-3 space-y-4">
                <div class="bg-[#070e1e]/90 border border-cyan-950/70 rounded-2xl p-5 shadow-2xl flex flex-col items-center">
                    <span class="text-xs text-slate-400 uppercase tracking-widest font-bold self-start mb-2">Student Integrity Index</span>
                    <div class="relative w-40 h-40 flex items-center justify-center my-2">
                        <svg class="w-full h-full transform -rotate-90" viewBox="0 0 120 120">
                            <circle cx="60" cy="60" r="50" fill="transparent" stroke="#111827" stroke-width="10"></circle>
                            <circle id="radial-progress" cx="60" cy="60" r="50" fill="transparent" stroke="#10b981" stroke-width="10" stroke-dasharray="314.15" stroke-dashoffset="0" stroke-linecap="round" class="transition-all duration-500"></circle>
                        </svg>
                        <div class="absolute flex flex-col items-center">
                            <span id="score-text" class="text-4xl font-black font-cyber text-emerald-400">100</span>
                            <span class="text-[10px] text-slate-500 uppercase tracking-widest">Score %</span>
                        </div>
                    </div>
                    <div class="w-full pt-3 border-t border-slate-800/80 flex justify-between text-xs font-mono mt-1">
                        <span class="text-slate-400">Violation Status:</span>
                        <span id="violation-label" class="text-emerald-400 font-bold">CLEAN</span>
                    </div>
                </div>

                <div class="bg-[#070e1e]/90 border border-cyan-950/70 rounded-2xl p-5 shadow-2xl">
                    <div class="flex justify-between items-center mb-3">
                        <span class="text-xs uppercase tracking-widest text-slate-300 font-bold">Audit Timeline</span>
                        <span class="text-[10px] text-cyan-400 font-mono">SQLite Auto Sync</span>
                    </div>
                    <div id="incident-stream" class="space-y-2.5 max-h-[350px] overflow-y-auto pr-1 text-xs">
                        <div class="p-4 bg-slate-900/40 border border-slate-800 rounded-xl text-center text-slate-500 text-[11px]">
                            Awaiting events. Posture compliant.
                        </div>
                    </div>
                </div>
            </div>

        </div>
    </div>

    <!-- Web Audio Siren -->
    <script>
        let audioCtx = null;
        let alarmEnabled = true;

        function toggleAudio() {
            alarmEnabled = !alarmEnabled;
            document.getElementById("audio-icon").innerText = alarmEnabled ? "🔔" : "🔕";
            document.getElementById("audio-text").innerText = alarmEnabled ? "ALARM ON" : "MUTED";
        }

        function playAlertTone() {
            if (!alarmEnabled) return;
            try {
                if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
                const osc = audioCtx.createOscillator();
                const gain = audioCtx.createGain();
                osc.type = "sawtooth";
                osc.frequency.setValueAtTime(800, audioCtx.currentTime);
                osc.frequency.exponentialRampToValueAtTime(350, audioCtx.currentTime + 0.35);
                gain.gain.setValueAtTime(0.15, audioCtx.currentTime);
                gain.gain.exponentialRampToValueAtTime(0.01, audioCtx.currentTime + 0.35);
                osc.connect(gain);
                gain.connect(audioCtx.destination);
                osc.start();
                osc.stop(audioCtx.currentTime + 0.35);
            } catch(e) {}
        }
    </script>

    <script>
        setInterval(() => {
            const now = new Date();
            document.getElementById('live-clock').innerText = now.toTimeString().substring(0, 8);
        }, 1000);

        let activeSelectedDesk = "DESK-04";
        const streamImg = document.getElementById("live-stream-img");
        const loaderBox = document.getElementById("loader-box");
        const standbyOverlay = document.getElementById("standby-overlay");
        const standbyDeskName = document.getElementById("standby-desk-name");
        const hudStatus = document.getElementById("hud-status");
        const connStatus = document.getElementById("conn-status");
        const pingDot = document.getElementById("ping-dot");

        const mYaw = document.getElementById("m-yaw");
        const mPitch = document.getElementById("m-pitch");
        const mMotion = document.getElementById("m-motion");
        const mDrops = document.getElementById("m-drops");
        const fpsCounter = document.getElementById("fps-counter");

        const scoreText = document.getElementById("score-text");
        const radialProg = document.getElementById("radial-progress");
        const violationLabel = document.getElementById("violation-label");
        const incidentStream = document.getElementById("incident-stream");

        const badgeD04 = document.getElementById("badge-DESK-04");
        const scoreD04 = document.getElementById("score-DESK-04");
        const barD04 = document.getElementById("bar-DESK-04");

        const ws = new WebSocket(`ws://${location.host}/ws/proctor`);
        ws.onopen = () => {
            connStatus.innerText = "STREAM LIVE";
            connStatus.className = "text-emerald-400 font-bold text-xs uppercase tracking-wider font-mono";
            pingDot.className = "w-2.5 h-2.5 rounded-full bg-emerald-500 animate-ping";
        };

        ws.onmessage = (event) => {
            const data = JSON.parse(event.data);
            if (data.frame) {
                loaderBox.classList.add("hidden");
                streamImg.src = "data:image/jpeg;base64," + data.frame;
            }

            const t = data.telemetry;
            if (!t) return;

            if (activeSelectedDesk === "DESK-04") {
                hudStatus.innerText = t.status;
                mYaw.innerText = (t.metrics.yaw ?? 0).toFixed(1) + "°";
                mPitch.innerText = (t.metrics.pitch ?? 0).toFixed(1) + "°";
                mMotion.innerText = (t.metrics.motion ?? 0).toFixed(1);
                mDrops.innerText = t.metrics.drops_used ?? "0/5";
                fpsCounter.innerText = (t.metrics.fps ?? 28) + " FPS";
                violationLabel.innerText = t.violation_type || "CLEAN";

                const score = t.integrity_score ?? 100;
                scoreText.innerText = score;
                const offset = 314.15 - (score / 100) * 314.15;
                radialProg.style.strokeDashoffset = offset;

                scoreD04.innerText = score + "%";
                barD04.style.width = score + "%";
                badgeD04.innerText = t.status;

                if (t.traffic_light.red) {
                    hudStatus.className = "absolute top-4 left-4 px-4 py-1.5 rounded-lg text-xs font-black tracking-widest bg-red-600 text-white glow-red animate-pulse";
                    radialProg.setAttribute("stroke", "#ef4444");
                    scoreText.className = "text-4xl font-black font-cyber text-red-500";
                    violationLabel.className = "text-red-400 font-bold";
                    badgeD04.className = "px-2 py-0.5 rounded text-[10px] font-bold bg-red-500/20 text-red-400 border border-red-500/40";
                    playAlertTone();
                    pushIncidentLog("DESK-04", t.violation_type, score);
                } else if (t.traffic_light.amber) {
                    hudStatus.className = "absolute top-4 left-4 px-4 py-1.5 rounded-lg text-xs font-black tracking-widest bg-amber-500 text-black glow-amber";
                    radialProg.setAttribute("stroke", "#f59e0b");
                    scoreText.className = "text-4xl font-black font-cyber text-amber-400";
                    violationLabel.className = "text-amber-400 font-bold";
                    badgeD04.className = "px-2 py-0.5 rounded text-[10px] font-bold bg-amber-500/20 text-amber-400 border border-amber-500/40";
                } else {
                    hudStatus.className = "absolute top-4 left-4 px-4 py-1.5 rounded-lg text-xs font-black tracking-widest bg-emerald-500 text-black glow-cyan";
                    radialProg.setAttribute("stroke", "#10b981");
                    scoreText.className = "text-4xl font-black font-cyber text-emerald-400";
                    violationLabel.className = "text-emerald-400 font-bold";
                    badgeD04.className = "px-2 py-0.5 rounded text-[10px] font-bold bg-emerald-500/20 text-emerald-400 border border-emerald-500/40";
                }
            }
        };

        ws.onclose = () => {
            connStatus.innerText = "DISCONNECTED";
            connStatus.className = "text-red-500 font-bold text-xs uppercase tracking-wider font-mono";
            pingDot.className = "w-2.5 h-2.5 rounded-full bg-red-500";
        };

        let lastIncidentTime = 0;
        function pushIncidentLog(deskId, type, score) {
            const now = Date.now();
            if (now - lastIncidentTime < 4000) return;
            lastIncidentTime = now;

            const timeStr = new Date().toTimeString().substring(0, 8);
            const card = document.createElement("div");
            card.className = "p-3 bg-red-950/40 border border-red-800/70 rounded-xl flex justify-between items-center";
            card.innerHTML = `
                <div>
                    <div class="font-bold text-red-400 text-xs">${deskId}: ${type}</div>
                    <div class="text-[10px] text-slate-400 font-mono">Anomaly registered (-10)</div>
                </div>
                <div class="text-right">
                    <span class="text-[10px] text-slate-500 font-mono">${timeStr}</span>
                    <div class="text-[10px] text-red-400 font-bold">${score}%</div>
                </div>
            `;
            if (incidentStream.children[0] && incidentStream.children[0].innerText.includes("Awaiting events")) {
                incidentStream.innerHTML = "";
            }
            incidentStream.prepend(card);
        }

        function selectDesk(deskId) {
            activeSelectedDesk = deskId;
            document.querySelectorAll("#desk-matrix > div").forEach(el => {
                el.classList.remove("border-cyan-500", "border-2");
            });
            const selected = document.getElementById("card-" + deskId);
            if (selected) {
                selected.classList.add("border-cyan-500", "border-2");
            }

            if (deskId === "DESK-04") {
                standbyOverlay.classList.add("hidden");
                document.getElementById("active-desk-banner").innerText = "STREAM // DESK-04 (PRIMARY LIVE)";
            } else {
                standbyOverlay.classList.remove("hidden");
                standbyDeskName.innerText = deskId;
                document.getElementById("active-desk-banner").innerText = `STREAM // ${deskId} (STANDBY)`;
                hudStatus.innerText = "STANDBY (COMPLIANT)";
                hudStatus.className = "absolute top-4 left-4 px-4 py-1.5 rounded-lg text-xs font-black tracking-widest bg-emerald-500 text-black";
                mYaw.innerText = "0.0°";
                mPitch.innerText = "0.0°";
                mMotion.innerText = "0.0";
                mDrops.innerText = "0/5";
                scoreText.innerText = "100";
                radialProg.style.strokeDashoffset = "0";
                radialProg.setAttribute("stroke", "#10b981");
                scoreText.className = "text-4xl font-black font-cyber text-emerald-400";
                violationLabel.innerText = "CLEAN";
                violationLabel.className = "text-emerald-400 font-bold";
            }
        }

        function issueManualWarning() {
            alert(`Manual Warning sent to ${activeSelectedDesk}`);
        }

        function resetDeskScore() {
            scoreText.innerText = "100";
            radialProg.style.strokeDashoffset = "0";
            radialProg.setAttribute("stroke", "#10b981");
            scoreText.className = "text-4xl font-black font-cyber text-emerald-400";
        }
    </script>
</body>
</html>
"""

@app.get("/")
async def get_dashboard():
    return HTMLResponse(DASHBOARD_HTML)

@app.websocket("/ws/proctor")
async def proctor_websocket(websocket: WebSocket):
    await websocket.accept()
    
    # Direct fast Laptop Camera
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

    engine = VisionEngine()

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                await asyncio.sleep(0.01)
                continue

            processed_frame = engine.process_frame(frame)
            telemetry = engine.latest_telemetry

            # Optimized compression for zero lag
            _, buffer = cv2.imencode(".jpg", processed_frame, [cv2.IMWRITE_JPEG_QUALITY, 35])
            b64_frame = base64.b64encode(buffer).decode("utf-8")

            payload = {
                "frame": b64_frame,
                "telemetry": telemetry
            }

            await websocket.send_text(json.dumps(payload))
            await asyncio.sleep(0.01)
    except WebSocketDisconnect:
        print("[*] Dashboard disconnected")
    except Exception as e:
        print(f"[!] Stream error: {e}")
    finally:
        cap.release()
        engine.close()

if __name__ == "__main__":
    print("[*] Vision-Guard Server: http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)