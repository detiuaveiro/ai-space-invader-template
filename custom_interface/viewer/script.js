import { GameClient } from '/aigf/framework.js';

const canvas = document.getElementById('game-canvas');
const ctx = canvas.getContext('2d');
const screenshotBtn = document.getElementById('screenshot-btn');
const recordBtn = document.getElementById('record-btn');
const videoDownload = document.getElementById('download-video');
const recordingStatus = document.getElementById('recording-status');
const canRecordCanvas = typeof MediaRecorder !== 'undefined' && typeof canvas.captureStream === 'function';
let mediaRecorder = null;
let mediaStream = null;
let recordingParts = [];
const playBtn = document.getElementById('play-btn');
const agentSelect = document.getElementById('agent-select');
const waveSelect = document.getElementById('wave-select');
const waveCap = document.getElementById('wave-cap');
const startWaveToggle = document.getElementById('start-wave-toggle');
const waveCapToggle = document.getElementById('wave-cap-toggle');
let waveControlsInitialised = false;
const overlayBtn = document.getElementById('overlay-btn');
const overlayLegend = document.getElementById('overlay-legend');
let overlayEnabled = false;
const resetBtn = document.getElementById('reset-btn');
const messageEl = document.getElementById('manual-status');
const resultEl = document.getElementById('result');
const historyBody = document.getElementById('history-body');
const historyEmpty = document.getElementById('history-empty');
const heldKeys = new Set();
const recordedRuns = new Set();
const history = []; // Stored only in this browser tab's session storage.
const historyStorageKey = 'space-invaders-session-history-v1';
try {
    const saved = JSON.parse(window.sessionStorage.getItem(historyStorageKey) || '[]');
    if (Array.isArray(saved)) {
        for (const run of saved) {
            if (!run || typeof run !== 'object') continue;
            history.push(run);
            if (typeof run.key === 'string') recordedRuns.add(run.key);
        }
    }
} catch {
    /* Storage can be unavailable or contain invalid data. */
}
const historyPageSize = 3;
let historyPage = 0;
const TILE_SIZE = 40;
let width = 11;
let height = 11;
let latestState = null;
let manualSocket = null;
let manualPlayerId = null;
let manualTimeout = null;
let pendingAutomatic = false;
let lastMoveAt = -Infinity;
let lastShotAt = -Infinity;
let agentOptions = '';
const agentMenu = document.getElementById('agent-options');
const COLORS = {
    grid: '#282828',
    text: '#F5F5F5',
    alienPalette: ['#64B5FF', '#65FF9B', '#FFD166'],
    diving: '#FF626B',
    laser: '#FF626B',
    exhaust: '#65FF9B',
    player: '#FFD166',
    cockpit: '#64B5FF',
};

canvas.width = width * TILE_SIZE;
canvas.height = height * TILE_SIZE;
const client = new GameClient();

// Record each server run only once, including after viewer reconnects.
function recordRun(outcome) {
    const data = latestState;
    if (!data?.run_id) return;
    const key = `${data.server_instance_id ?? 'legacy'}:${data.run_id}`;
    if (recordedRuns.has(key)) return;
    recordedRuns.add(key);
    history.unshift({
        key,
        mode: data.agent_name || 'External agent',
        difficulty: data.difficulty === 'hard' ? 'Hard' : 'Standard',
        score: data.score,
        wave: data.wave,
        outcome,
        seed: data.run_seed ?? 'Random',
    });
    historyPage = 0;
    try {
        window.sessionStorage.setItem(historyStorageKey, JSON.stringify(history));
    } catch {
        /* Keep using in-memory history if storage is unavailable or full. */
    }
    renderHistory();
}

function renderHistory() {
    historyEmpty.hidden = history.length > 0;
    historyBody.replaceChildren();
    document.getElementById('history-count').textContent = `${history.length} ${history.length === 1 ? 'run' : 'runs'}`;
    const pages = Math.ceil(history.length / historyPageSize);
    document.getElementById('history-pages').hidden = pages <= 1;
    document.getElementById('history-page').textContent = `${historyPage + 1} / ${pages}`;
    document.getElementById('history-newer').disabled = historyPage === 0;
    document.getElementById('history-older').disabled = historyPage >= pages - 1;
    history.slice(historyPage * historyPageSize, (historyPage + 1) * historyPageSize).forEach((run) => {
        const item = document.createElement('li');
        item.className = 'history-run';
        const heading = document.createElement('div');
        heading.className = 'run-heading';
        const mode = document.createElement('span');
        mode.className = 'run-mode';
        mode.textContent = run.mode;
        const score = document.createElement('strong');
        score.className = 'run-score';
        score.textContent = run.score;
        const detail = document.createElement('span');
        detail.className = 'run-detail';
        detail.textContent = `${run.difficulty || 'Standard'} · Wave ${run.wave} · ${run.outcome} · Seed ${run.seed}`;
        heading.append(mode, score);
        item.append(heading, detail);
        historyBody.append(item);
    });
}

renderHistory();
document.getElementById('history-newer').onclick = () => {
    if (historyPage > 0) {
        historyPage--;
        renderHistory();
    }
};
document.getElementById('history-older').onclick = () => {
    if ((historyPage + 1) * historyPageSize < history.length) {
        historyPage++;
        renderHistory();
    }
};

function releaseKeyboard() {
    const socket = manualSocket;
    manualSocket = null;
    manualPlayerId = null;
    heldKeys.clear();
    clearTimeout(manualTimeout);
    if (socket) socket.close();
}

// Derive button and selector states from the current run and connection.
function renderControls() {
    const connected = client.ws?.readyState === WebSocket.OPEN;
    const busy = latestState?.player_id != null;
    const enabled = latestState?.ui_controls === true;
    const starting = latestState?.automatic_pending === true;
    const owned = !!manualSocket || (busy && latestState.control_mode === 'automatic');
    const label = owned ? (latestState?.paused ? 'Resume game' : 'Pause game') : 'Play';
    if (playBtn.textContent !== label) playBtn.textContent = label;
    playBtn.disabled =
        !enabled ||
        !connected ||
        !latestState ||
        pendingAutomatic ||
        starting ||
        (busy && !owned) ||
        (!!manualSocket && manualPlayerId === null) ||
        !agentSelect.value;
    playBtn.dataset.active = String(owned);
    playBtn.dataset.paused = String(owned && !!latestState?.paused);
    playBtn.dataset.mode = agentSelect.value;
    overlayBtn.disabled = !enabled || !connected;
    const activeName = busy ? latestState.agent_name : agentSelect.textContent;
    const selectedKinds = {
        centroid: 'weighted',
        simple_centroid: 'simple',
        random: 'random',
        ppo: 'ppo',
    };
    const runningKinds = {
        'Centroid agent': 'weighted',
        'Simple centroid agent': 'simple',
        'Random agent': 'random',
        'PPO agent': 'ppo',
    };
    let kind = selectedKinds[agentSelect.value] || 'manual';
    if (busy) {
        if (latestState.control_mode === 'automatic') {
            kind = runningKinds[activeName] || 'external';
        } else {
            kind = latestState.control_mode === 'manual' ? 'manual' : 'external';
        }
    }
    const overlay = latestState?.overlay;
    const centroidAgent = kind === 'weighted' || kind === 'simple';
    document.getElementById('overlay-details').hidden = !centroidAgent;
    document.getElementById('overlay-centroid-label').textContent =
        kind === 'simple' ? 'Unweighted centroid' : 'Weighted centroid';
    const legalCount = latestState?.valid_actions?.length ?? 0;
    let overlayMessage;
    if (overlay && centroidAgent) {
        overlayMessage = overlay.holding
            ? kind === 'weighted'
                ? 'Holding during attack'
                : 'Tracking during attack'
            : 'Tracking centroid';
    } else if (centroidAgent) {
        overlayMessage = `Start ${activeName} to see its overlay.`;
    } else if (kind === 'random') {
        overlayMessage = `Random agent chooses among legal actions and idle. ${busy ? `${legalCount} actions available.` : 'Start a run to see available actions.'}`;
    } else if (kind === 'ppo') {
        overlayMessage = 'PPO uses its trained policy to choose actions from the game state.';
    } else if (kind === 'manual') {
        overlayMessage = `Manual control: move with A/D or arrows; shoot with Space. ${busy ? `${legalCount} actions available.` : ''}`;
    } else {
        overlayMessage = 'External agent: its decision process is not available.';
    }
    document.getElementById('overlay-state').textContent = overlayMessage;
    const waveSettingsLocked = !enabled || !connected || busy || !!manualSocket || pendingAutomatic || starting;
    startWaveToggle.disabled = waveSettingsLocked;
    waveCapToggle.disabled = waveSettingsLocked;
    waveSelect.disabled = waveSettingsLocked || !startWaveToggle.checked;
    waveCap.disabled = waveSettingsLocked || !waveCapToggle.checked;
    waveSelect.hidden = !startWaveToggle.checked;
    waveCap.hidden = !waveCapToggle.checked;
    agentSelect.disabled = !enabled || !connected || busy || !!manualSocket || pendingAutomatic || starting;
    if (agentSelect.disabled) closeAgentMenu();
    document.getElementById('keyboard-hint').hidden = agentSelect.value !== 'manual';
    resetBtn.disabled =
        !enabled ||
        !connected ||
        !latestState ||
        pendingAutomatic ||
        (!busy &&
            !manualSocket &&
            !latestState.game_over &&
            !latestState.cap_reached &&
            latestState.control_mode === null);
    screenshotBtn.disabled = !latestState;
    recordBtn.disabled = !canRecordCanvas || (!latestState && !mediaRecorder);
    const isRecording = mediaRecorder?.state === 'recording';
    recordBtn.textContent = isRecording ? 'Stop recording' : 'Record video';
    recordBtn.dataset.recording = String(isRecording);
    recordingStatus.dataset.recording = String(isRecording);
    if (isRecording && !recordingStatus.textContent) recordingStatus.textContent = 'Recording';
    if (!isRecording && recordingStatus.textContent === 'Recording') recordingStatus.textContent = '';
}

function closeAgentMenu() {
    agentMenu.hidden = true;
    agentSelect.setAttribute('aria-expanded', 'false');
}

function navigateAgentMenu(event) {
    const items = Array.from(agentMenu.children);
    const index = items.indexOf(document.activeElement);
    if (event.key === 'Escape') {
        event.preventDefault();
        closeAgentMenu();
        agentSelect.focus();
    } else if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
        event.preventDefault();
        const direction = event.key === 'ArrowDown' ? 1 : -1;
        items[(index + direction + items.length) % items.length]?.focus();
    } else if (event.key === 'Tab') closeAgentMenu();
}

agentSelect.onclick = () => {
    const open = agentMenu.hidden;
    agentMenu.hidden = !open;
    agentSelect.setAttribute('aria-expanded', String(open));
};
agentSelect.addEventListener('keydown', (event) => {
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
        event.preventDefault();
        agentMenu.hidden = false;
        agentSelect.setAttribute('aria-expanded', 'true');
        const items = Array.from(agentMenu.children);
        (event.key === 'ArrowUp' ? items.at(-1) : items[0])?.focus();
    } else if (event.key === 'Escape') closeAgentMenu();
});
document.addEventListener('pointerdown', (event) => {
    if (!agentSelect.contains(event.target) && !agentMenu.contains(event.target)) closeAgentMenu();
});

client.onSetup = (data) => {
    width = data.width;
    height = data.height;
    canvas.width = width * TILE_SIZE;
    canvas.height = height * TILE_SIZE;
};

client.onUpdate = (data) => {
    const previous = latestState;
    latestState = data;
    document.getElementById('version-label').textContent =
        `CUSTOM · ${data.difficulty === 'hard' ? 'HARD' : 'STANDARD'}`;
    if (!waveControlsInitialised && data.ui_controls) {
        startWaveToggle.checked = (data.start_wave ?? 1) !== 1;
        waveCapToggle.checked = data.wave_cap != null;
        waveControlsInitialised = true;
    }
    if (document.activeElement !== waveCap && data.wave_cap != null) waveCap.value = String(data.wave_cap);
    if (data.start_wave != null && document.activeElement !== waveSelect) waveSelect.value = String(data.start_wave);
    pendingAutomatic = false;
    const options = JSON.stringify(data.available_agents || []);
    if (options !== agentOptions) {
        agentOptions = options;
        agentMenu.replaceChildren();
        const agents = [{ id: 'manual', name: 'Manual' }, ...(data.available_agents || [])];
        if (!agents.some((agent) => agent.id === agentSelect.value)) {
            agentSelect.value = agents[0]?.id || '';
        }
        agents.forEach((agent) => {
            const option = document.createElement('button');
            option.type = 'button';
            option.className = 'agent-option';
            option.value = agent.id;
            option.textContent = agent.name;
            option.setAttribute('role', 'option');
            option.setAttribute('aria-selected', String(agent.id === agentSelect.value));
            option.onclick = (event) => {
                agentSelect.value = agent.id;
                agentSelect.textContent = agent.name;
                for (const item of agentMenu.children) {
                    item.setAttribute('aria-selected', String(item.value === agent.id));
                }
                closeAgentMenu();
                // Mouse selection leaves no lingering focused highlight.
                if (event.detail === 0) agentSelect.focus();
                else {
                    option.blur();
                    agentSelect.blur();
                }
                renderControls();
            };
            option.addEventListener('keydown', (event) => navigateAgentMenu(event));
            agentMenu.append(option);
        });
        agentSelect.textContent = agents.find((agent) => agent.id === agentSelect.value)?.name || 'No agents';
    }
    if (data.cap_reached) {
        recordRun(`Cap reached (${data.waves_cleared} cleared)`);
        if (!previous?.cap_reached) releaseKeyboard();
        resultEl.hidden = false;
        resultEl.textContent = `Cap reached · ${data.waves_cleared} waves cleared · Score: ${data.score} · Lives remaining: ${data.lives}`;
    } else if (data.game_over) {
        recordRun('Game over');
        if (!previous?.game_over) releaseKeyboard();
        resultEl.hidden = false;
        resultEl.textContent = `Game over · Final score: ${data.score} · Wave reached: ${data.wave}`;
    } else {
        resultEl.hidden = true;
        // Clear input across resets and ownership changes.
        if (previous?.run_id !== data.run_id || data._framework.state !== 'RUNNING') heldKeys.clear();
        if (manualPlayerId !== null && data.player_id !== manualPlayerId) releaseKeyboard();
    }
    for (const key of ['score', 'lives', 'wave', 'high_score']) {
        document.getElementById(key).textContent = data[key];
    }
    const status = document.getElementById('status');
    status.textContent = data.game_over ? 'GAME OVER' : data.player_id != null ? 'PLAYING' : 'READY';
    status.className = 'status';
    status.dataset.state = data.cap_reached
        ? 'paused'
        : data.game_over
          ? 'game-over'
          : data.player_id != null
            ? 'playing'
            : data.control_mode
              ? 'stopped'
              : 'ready';
    status.textContent = data.cap_reached
        ? 'Cap reached'
        : data.game_over
          ? 'Game over'
          : data.player_id != null
            ? 'Playing'
            : data.control_mode
              ? 'Stopped'
              : 'Ready';
    if (data.paused) {
        status.dataset.state = 'paused';
        status.textContent = 'Paused';
    }
    if (data.automatic_pending) {
        status.dataset.state = 'connecting';
        status.textContent = 'Starting';
    }
    messageEl.textContent = !data.ui_controls
        ? 'Evaluation server · viewer only.'
        : data.control_error
          ? data.control_error
          : data.automatic_pending
            ? 'Starting the selected agent…'
            : data.paused
              ? 'Game paused. Resume to continue, or Reset to start over.'
              : data.cap_reached
                ? 'Wave cap reached. Press Play for a new run.'
                : data.game_over
                  ? 'Press Play to start a new game.'
                  : manualSocket
                    ? 'A/D or ←/→ to move · Space to shoot. Click the game to focus.'
                    : data.control_mode === 'automatic' && data.player_id != null
                      ? `${data.agent_name} is playing.`
                      : data.player_id != null
                        ? 'An external agent is playing. Stop it to choose another mode.'
                        : 'Choose an agent, then press Play.';
    if (previous?.paused && !data.paused && manualSocket && data.player_id === manualPlayerId) canvas.focus();
    const overlay = data.overlay;
    document.getElementById('overlay-tolerance').textContent = overlay ? `±${overlay.centroid_tolerance} cells` : '';
    document.getElementById('overlay-distance').textContent = overlay ? `${overlay.shoot_distance} cells` : '';
    renderControls();
    draw(data);
};

function playManually() {
    if (manualSocket) {
        heldKeys.clear();
        if (manualPlayerId !== null) {
            client.sendAction({
                action: latestState?.paused ? 'resume_play' : 'pause_play',
                run_id: latestState?.run_id,
            });
        }
        return;
    }
    if (!latestState || latestState.player_id != null) return;
    const socket = new WebSocket(GameClient.wsUrl());
    manualSocket = socket;
    lastMoveAt = -Infinity;
    lastShotAt = -Infinity;
    messageEl.textContent = 'Connecting keyboard controls…';
    renderControls();
    manualTimeout = setTimeout(() => {
        if (manualSocket === socket) {
            releaseKeyboard();
            renderControls();
            messageEl.textContent = 'Connection timed out. Try again.';
        }
    }, 5000);
    socket.onopen = () => {
        if (manualSocket === socket) socket.send(JSON.stringify({ client: 'agent', name: 'Browser keyboard' }));
    };
    socket.onmessage = (event) => {
        if (manualSocket !== socket) return;
        const data = JSON.parse(event.data);
        if (data.type === 'setup') {
            manualPlayerId = data.player_id;
            clearTimeout(manualTimeout);
            canvas.focus();
        } else if (data.type === 'reset') heldKeys.clear();
    };
    const disconnected = () => {
        if (manualSocket === socket) {
            releaseKeyboard();
            renderControls();
            messageEl.textContent = 'Keyboard disconnected. Try Play manually again.';
        }
    };
    socket.onerror = disconnected;
    socket.onclose = disconnected;
}

function playAutomatically() {
    if (latestState?.control_mode === 'automatic' && latestState.player_id != null) {
        client.sendAction({ action: latestState.paused ? 'resume_play' : 'pause_play', run_id: latestState.run_id });
    } else {
        pendingAutomatic = true;
        client.sendAction({ action: 'play_automatic', agent: agentSelect.value });
        renderControls();
    }
}
playBtn.onclick = () => {
    if (manualSocket || agentSelect.value === 'manual') playManually();
    else playAutomatically();
};

overlayBtn.onclick = () => {
    overlayEnabled = !overlayEnabled;
    overlayBtn.setAttribute('aria-pressed', String(overlayEnabled));
    overlayBtn.textContent = overlayEnabled ? 'Hide agent overlay' : 'Show agent overlay';
    overlayLegend.hidden = !overlayEnabled;
    client.sendAction({ action: 'set_overlay', enabled: overlayEnabled });
    if (latestState) draw(latestState);
};

startWaveToggle.onchange = () => {
    if (!startWaveToggle.checked) {
        waveSelect.value = '1';
        client.sendAction({ action: 'set_start_wave', wave: 1 });
    } else {
        const wave = Number(waveSelect.value);
        client.sendAction({
            action: 'set_start_wave',
            wave: Number.isInteger(wave) && wave >= 1 && wave <= 99 ? wave : 1,
        });
    }
    renderControls();
};

waveCapToggle.onchange = () => {
    if (!waveCapToggle.checked) {
        client.sendAction({ action: 'set_wave_cap', cap: null });
    } else {
        const cap = Number(waveCap.value);
        const selected = Number.isInteger(cap) && cap >= 1 && cap <= 9999 ? cap : 100;
        waveCap.value = String(selected);
        client.sendAction({ action: 'set_wave_cap', cap: selected });
    }
    renderControls();
};

waveCap.onchange = () => {
    const value = waveCap.value.trim();
    const cap = Number(value);
    if (!value || !Number.isInteger(cap) || cap < 1 || cap > 9999) {
        waveCap.value = String(latestState?.wave_cap ?? 100);
        return;
    }
    client.sendAction({ action: 'set_wave_cap', cap });
};

waveSelect.onchange = () => {
    const wave = Number(waveSelect.value);
    if (!waveSelect.value || !Number.isInteger(wave) || wave < 1 || wave > 99) {
        waveSelect.value = String(latestState?.start_wave ?? 1);
        return;
    }
    client.sendAction({ action: 'set_start_wave', wave });
};

resetBtn.onclick = () => {
    if (latestState?.player_id != null) recordRun('Reset');
    releaseKeyboard();
    client.sendCommand('RESET');
};

// Throttle held keys so browser input does not flood the server.
function sendKeyboardActions(now) {
    if (
        !manualSocket ||
        manualSocket.readyState !== WebSocket.OPEN ||
        manualPlayerId === null ||
        latestState?.player_id !== manualPlayerId ||
        latestState.game_over ||
        latestState._framework.state !== 'RUNNING' ||
        document.activeElement !== canvas ||
        document.hidden
    )
        return;
    const west = heldKeys.has('KeyA') || heldKeys.has('ArrowLeft');
    const east = heldKeys.has('KeyD') || heldKeys.has('ArrowRight');
    if (west !== east && now - lastMoveAt >= 100) {
        manualSocket.send(JSON.stringify({ action: 'move', direction: west ? 'WEST' : 'EAST' }));
        lastMoveAt = now;
    }
    if (heldKeys.has('Space') && now - lastShotAt >= 100) {
        manualSocket.send(JSON.stringify({ action: 'shoot' }));
        lastShotAt = now;
    }
}
canvas.addEventListener('click', () => canvas.focus());
document.addEventListener('keydown', (event) => {
    if (!manualSocket || document.activeElement !== canvas || event.ctrlKey || event.metaKey || event.altKey) return;
    if (!['KeyA', 'KeyD', 'ArrowLeft', 'ArrowRight', 'Space'].includes(event.code)) return;
    event.preventDefault();
    if (event.repeat) return;
    heldKeys.add(event.code);
    sendKeyboardActions(performance.now());
});
document.addEventListener('keyup', (event) => heldKeys.delete(event.code));
canvas.addEventListener('blur', () => heldKeys.clear());
window.addEventListener('blur', () => heldKeys.clear());
document.addEventListener('visibilitychange', () => heldKeys.clear());
window.addEventListener('pagehide', releaseKeyboard);
setInterval(() => {
    sendKeyboardActions(performance.now());
    if (client.ws?.readyState !== WebSocket.OPEN) {
        heldKeys.clear();
        pendingAutomatic = false;
        messageEl.textContent = 'Connection lost. Waiting for the server…';
        renderControls();
    }
}, 25);

// Decorative vector shapes only. All positions come directly from server state.
// Flat translucent layers avoid costly blur filters or an extra animation loop.
// Visual-only hash: mixed colours, stable within a wave, no gameplay RNG calls.
function alienColor(index, wave) {
    let value = (index + 1) ^ Math.imul(wave || 1, 0x9e3779b9);
    value = Math.imul(value ^ (value >>> 16), 0x85ebca6b);
    value = Math.imul(value ^ (value >>> 13), 0xc2b2ae35);
    value = (value ^ (value >>> 16)) >>> 0;
    return COLORS.alienPalette[value % COLORS.alienPalette.length];
}

function drawAlien(alien, wave) {
    const x = alien.x * TILE_SIZE + TILE_SIZE / 2;
    const y = canvas.height - (alien.y + 1) * TILE_SIZE + TILE_SIZE / 2;
    const color = alien.is_diving ? COLORS.diving : alienColor(alien.index, wave);
    const shape = alien.index % 3;
    ctx.save();
    ctx.translate(x, y);
    // Two 0.4-cell radii sum to the game's 0.8-cell ship/alien collision threshold.
    ctx.strokeStyle = alien.is_diving ? COLORS.diving : color;
    ctx.globalAlpha = 0.3;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(0, 0, TILE_SIZE * 0.4, 0, Math.PI * 2);
    ctx.stroke();

    ctx.globalAlpha = alien.is_diving ? 0.16 : 0.07;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(0, 0, 18, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.fillStyle = color;

    // Three silhouettes: winged scout, crab and small saucer.
    ctx.beginPath();
    if (shape === 0) {
        ctx.moveTo(-14, 7);
        ctx.lineTo(-11, -3);
        ctx.lineTo(-5, -9);
        ctx.lineTo(5, -9);
        ctx.lineTo(11, -3);
        ctx.lineTo(14, 7);
        ctx.lineTo(6, 9);
        ctx.lineTo(0, 5);
        ctx.lineTo(-6, 9);
    } else if (shape === 1) {
        ctx.moveTo(-13, 7);
        ctx.lineTo(-13, -2);
        ctx.lineTo(-7, -9);
        ctx.lineTo(7, -9);
        ctx.lineTo(13, -2);
        ctx.lineTo(13, 7);
        ctx.lineTo(7, 9);
        ctx.lineTo(-7, 9);
    } else {
        ctx.ellipse(0, 0, 14, 10, 0, 0, Math.PI * 2);
    }
    ctx.closePath();
    ctx.fill();

    // Antennae and feet make the silhouette readable at the actual game size.
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(-7, -7);
    ctx.lineTo(-10, -12);
    ctx.moveTo(7, -7);
    ctx.lineTo(10, -12);
    ctx.moveTo(-8, 7);
    ctx.lineTo(-10, 12);
    ctx.moveTo(8, 7);
    ctx.lineTo(10, 12);
    ctx.stroke();

    ctx.fillStyle = '#10212B';
    ctx.fillRect(-9, -3, 18, 6);
    ctx.fillStyle = COLORS.text;
    ctx.fillRect(-6, -2, 3, 3);
    ctx.fillRect(3, -2, 3, 3);
    ctx.globalAlpha = 0.45;
    ctx.fillRect(-4, -7, 8, 1.5);
    ctx.globalAlpha = 1;

    if (alien.is_diving) {
        ctx.strokeStyle = COLORS.diving;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(0, 0, 18, Math.PI * 1.1, Math.PI * 1.9);
        ctx.moveTo(-4, 15);
        ctx.lineTo(0, 18);
        ctx.lineTo(4, 15);
        ctx.stroke();
    }
    ctx.restore();
}

function drawPlayer(state) {
    const x = state.player_x * TILE_SIZE + TILE_SIZE / 2;
    const y = canvas.height - (state.player_y + 1) * TILE_SIZE + TILE_SIZE / 2;
    ctx.save();
    ctx.translate(x, y);
    ctx.strokeStyle = COLORS.cockpit;
    ctx.globalAlpha = 0.45;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(0, 0, TILE_SIZE * 0.4, 0, Math.PI * 2);
    ctx.stroke();
    ctx.globalAlpha = 1;

    // Compact blue exhaust, with a bright mint core.
    ctx.fillStyle = COLORS.cockpit;
    ctx.globalAlpha = 0.25;
    ctx.beginPath();
    ctx.moveTo(-5, 10);
    ctx.lineTo(0, 19);
    ctx.lineTo(5, 10);
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.fillStyle = COLORS.exhaust;
    ctx.beginPath();
    ctx.moveTo(-2, 11);
    ctx.lineTo(0, 17);
    ctx.lineTo(2, 11);
    ctx.fill();

    // Swept wings and a pointed gold fuselage.
    ctx.fillStyle = COLORS.player;
    ctx.beginPath();
    ctx.moveTo(0, -16);
    ctx.lineTo(15, 11);
    ctx.lineTo(6, 8);
    ctx.lineTo(4, 12);
    ctx.lineTo(-4, 12);
    ctx.lineTo(-6, 8);
    ctx.lineTo(-15, 11);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = '#AE7C2C';
    ctx.beginPath();
    ctx.moveTo(0, -12);
    ctx.lineTo(0, 10);
    ctx.lineTo(-4, 7);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = COLORS.cockpit;
    ctx.beginPath();
    ctx.ellipse(0, -3, 3, 5, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = COLORS.text;
    ctx.globalAlpha = 0.8;
    ctx.fillRect(-1, -6, 1.5, 3);
    ctx.restore();
}

function drawLaser(laser) {
    const x = laser.x * TILE_SIZE + TILE_SIZE / 2;
    const y = canvas.height - (laser.y + 1) * TILE_SIZE;
    // Keep the visible leading tip at the true collision position. The tail
    // reaches towards the launch column without extending below the ship nose.
    const originY = canvas.height - TILE_SIZE / 2 - 16;
    const tailY = Math.min(originY, y + 28);
    ctx.save();
    ctx.strokeStyle = COLORS.laser;
    ctx.lineCap = 'round';
    ctx.globalAlpha = 0.15;
    ctx.lineWidth = 8;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x, tailY);
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x, tailY);
    ctx.stroke();
    ctx.strokeStyle = COLORS.text;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x, tailY);
    ctx.stroke();
    ctx.restore();
}

// The overlay is visual only; it never changes the agent or game state.
function drawAgentOverlay(state) {
    const overlay = state.overlay;
    if (!overlayEnabled || !overlay) return;
    const playerX = state.player_x * TILE_SIZE + TILE_SIZE / 2;
    const playerY = canvas.height - (state.player_y + 1) * TILE_SIZE + TILE_SIZE / 2;
    ctx.save();
    ctx.strokeStyle = '#65FF9B';
    ctx.globalAlpha = 0.7;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    ctx.arc(playerX, playerY, overlay.shoot_distance * TILE_SIZE, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);
    if (overlay.centroid_x != null) {
        const x = overlay.centroid_x * TILE_SIZE + TILE_SIZE / 2;
        ctx.fillStyle = '#64B5FF';
        ctx.globalAlpha = 0.22;
        ctx.fillRect(
            x - overlay.centroid_tolerance * TILE_SIZE,
            playerY - 12,
            2 * overlay.centroid_tolerance * TILE_SIZE,
            24,
        );
        ctx.fillStyle = COLORS.player;
        ctx.globalAlpha = 1;
        ctx.beginPath();
        ctx.arc(x, playerY, 5, 0, Math.PI * 2);
        ctx.fill();
    }
    ctx.restore();
}

function draw(state) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = COLORS.grid;
    for (let x = 0; x < width; x++) {
        for (let y = 0; y < height; y++) {
            ctx.beginPath();
            ctx.arc(x * TILE_SIZE + TILE_SIZE / 2, y * TILE_SIZE + TILE_SIZE / 2, 1.5, 0, Math.PI * 2);
            ctx.fill();
        }
    }
    for (const laser of state.lasers || []) drawLaser(laser);
    for (const alien of state.aliens || []) {
        if (alien.active) drawAlien(alien, state.wave);
    }
    drawAgentOverlay(state);
    drawPlayer(state);

    if (state.game_over) {
        ctx.fillStyle = 'rgba(8, 8, 8, 0.88)';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.fillStyle = COLORS.text;
        ctx.font = '600 22px "Source Sans 3"';
        ctx.textAlign = 'center';
        ctx.fillText('GAME OVER', canvas.width / 2, canvas.height / 2 - 40);
        ctx.font = '400 18px "Source Sans 3"';
        ctx.fillText(`Final Score: ${state.score}`, canvas.width / 2, canvas.height / 2 + 10);
        ctx.fillText(`Max Score: ${state.high_score}`, canvas.width / 2, canvas.height / 2 + 50);
        ctx.fillText(`Wave: ${state.wave}`, canvas.width / 2, canvas.height / 2 + 90);
    }
}

function captureFilename(extension) {
    const state = latestState || {};
    const mode = (state.agent_name || agentSelect.textContent || 'game')
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
    const difficulty = state.difficulty === 'hard' ? 'hard' : 'standard';
    const seed = state.run_seed ?? 'unseeded';
    const stamp = new Date().toISOString().replace(/[:.]/g, '-');
    return `space-invaders-${difficulty}-${mode}-seed-${seed}-wave-${state.wave || 1}-${stamp}.${extension}`;
}

function downloadCapture(blob, filename) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.append(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

screenshotBtn.onclick = () => {
    canvas.toBlob((blob) => {
        if (!blob) {
            recordingStatus.textContent = 'Could not create screenshot';
            return;
        }
        downloadCapture(blob, captureFilename('png'));
        recordingStatus.textContent = 'Screenshot saved';
    }, 'image/png');
};

function startRecording() {
    let mimeType;
    if (videoDownload.href.startsWith('blob:')) URL.revokeObjectURL(videoDownload.href);
    videoDownload.hidden = true;
    try {
        const supportedTypes = [
            'video/webm;codecs=vp9',
            'video/webm;codecs=vp8',
            'video/webm',
            'video/mp4',
        ];
        mimeType = supportedTypes.find((type) => MediaRecorder.isTypeSupported(type));
        mediaStream = canvas.captureStream(30);
        recordingParts = [];
        mediaRecorder = new MediaRecorder(mediaStream, mimeType ? { mimeType } : undefined);
    } catch (error) {
        mediaStream?.getTracks().forEach((track) => track.stop());
        mediaStream = null;
        recordingStatus.textContent = `Recording unavailable: ${error.message}`;
        return;
    }
    mediaRecorder.ondataavailable = (event) => {
        if (event.data.size) recordingParts.push(event.data);
    };
    mediaRecorder.onerror = () => {
        recordingStatus.textContent = 'Recording stopped because of a browser error';
        stopRecording();
    };
    mediaRecorder.onstop = () => {
        const type = mediaRecorder.mimeType || 'video/webm';
        const extension = type.includes('mp4') ? 'mp4' : 'webm';
        if (recordingParts.length) {
            videoDownload.href = URL.createObjectURL(new Blob(recordingParts, { type }));
            videoDownload.download = captureFilename(extension);
            videoDownload.hidden = false;
            recordingStatus.textContent = 'Video ready to download';
        } else {
            recordingStatus.textContent = 'No video frames were captured';
        }
        mediaStream?.getTracks().forEach((track) => track.stop());
        mediaStream = null;
        mediaRecorder = null;
        recordingParts = [];
        renderControls();
    };
    try {
        mediaRecorder.start(1000);
    } catch (error) {
        mediaStream?.getTracks().forEach((track) => track.stop());
        mediaStream = null;
        mediaRecorder = null;
        recordingParts = [];
        recordingStatus.textContent = `Recording unavailable: ${error.message}`;
        renderControls();
        return;
    }
    recordingStatus.textContent = 'Recording';
    renderControls();
}

function stopRecording() {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        recordingStatus.textContent = 'Saving video…';
        mediaRecorder.stop();
    }
}

recordBtn.onclick = () => {
    if (mediaRecorder?.state === 'recording') stopRecording();
    else startRecording();
};
