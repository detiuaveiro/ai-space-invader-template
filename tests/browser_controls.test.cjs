const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

function viewer(storage = new Map()) {
    const handlers = {};
    const elements = {};
    const context = new Proxy({}, { get: () => () => {} });
    const doc = { hidden: false, addEventListener: (key, fn) => (handlers[key] = fn) };
    function element() {
        return {
            value: '',
            dataset: {},
            children: [],
            attributes: {},
            textWrites: 0,
            get textContent() {
                return this.text || '';
            },
            set textContent(value) {
                this.text = value;
                this.textWrites += 1;
            },
            setAttribute(key, value) {
                this.attributes[key] = value;
            },
            getAttribute(key) {
                return this.attributes[key];
            },
            contains(target) {
                return this === target || this.children.includes(target);
            },
            blur() {
                if (doc.activeElement === this) doc.activeElement = null;
            },
            addEventListener() {},
            getContext: () => context,
            focus() {
                doc.activeElement = this;
            },
            append(...items) {
                this.children.push(...items);
                if (!this.value && items[0]?.value) this.value = items[0].value;
            },
            replaceChildren() {
                this.children = [];
                this.value = '';
            },
        };
    }
    doc.getElementById = (id) => {
        if (!elements[id]) {
            elements[id] = element();
            if (id === 'agent-options') elements[id].hidden = true;
        }
        return elements[id];
    };
    doc.createElement = element;
    class Socket {
        static OPEN = 1;
        constructor() {
            this.readyState = 1;
            this.sent = [];
            Socket.last = this;
        }
        send(data) {
            this.sent.push(JSON.parse(data));
        }
        close() {
            this.readyState = 3;
            this.onclose?.();
        }
    }
    class Client {
        constructor() {
            this.ws = { readyState: 1 };
            this.actions = [];
            Client.last = this;
        }
        static wsUrl() {
            return 'ws://localhost/ws';
        }
        sendAction(data) {
            this.actions.push(data);
        }
        sendCommand(command) {
            this.actions.push({ command });
        }
    }
    const sessionStorage = {
        getItem: (key) => storage.get(key) ?? null,
        setItem: (key, value) => storage.set(key, value),
    };
    const box = vm.createContext({
        document: doc,
        window: { addEventListener() {}, sessionStorage },
        WebSocket: Socket,
        GameClient: Client,
        performance: { now: () => 0 },
        setTimeout: () => 1,
        clearTimeout() {},
        setInterval() {},
    });
    const source = fs.readFileSync(path.join(__dirname, '../custom_interface/viewer/script.js'), 'utf8');
    vm.runInContext(source.replace(/^import .*;\n/, ''), box);
    function update(extra = {}) {
        Client.last.onUpdate({
            ui_controls: true,
            player_id: null,
            run_id: 0,
            control_mode: null,
            available_agents: [{ id: 'random', name: 'Random agent' }],
            aliens: [],
            lasers: [],
            player_x: 5,
            player_y: 0,
            game_over: false,
            score: 0,
            wave: 1,
            _framework: { state: 'RUNNING' },
            ...extra,
        });
    }
    return { elements, update, Client, Socket };
}

test('Manual is selected by default and the single Play button starts it', () => {
    const { elements, update, Socket } = viewer();
    update();
    assert.equal(elements['agent-select'].value, 'manual');
    assert.equal(elements['play-btn'].textContent, 'Play');
    elements['play-btn'].onclick();
    Socket.last.onopen();
    assert.equal(Socket.last.sent[0].client, 'agent');
});

test('manual pause retains its connection; only Resume and Reset remain enabled', () => {
    const { elements, update, Client, Socket } = viewer();
    update();
    elements['play-btn'].onclick();
    const socket = Socket.last;
    socket.onmessage({ data: JSON.stringify({ type: 'setup', player_id: 7 }) });
    const state = { player_id: 7, run_id: 3, control_mode: 'manual', agent_name: 'Manual', score: 80 };
    update(state);
    elements['play-btn'].onclick();
    assert.equal(Client.last.actions.at(-1).action, 'pause_play');
    assert.equal(socket.readyState, 1);
    update({ ...state, paused: true });
    assert.equal(elements['play-btn'].textContent, 'Resume game');
    assert.equal(elements['play-btn'].disabled, false);
    assert.equal(elements['agent-select'].disabled, true);
    assert.equal(elements['reset-btn'].disabled, false);
    assert.equal(elements['history-body'].children.length, 0);
    elements['play-btn'].onclick();
    assert.equal(Client.last.actions.at(-1).action, 'resume_play');
    update({ ...state, paused: false });
    assert.equal(elements['play-btn'].textContent, 'Pause game');
    elements['reset-btn'].onclick();
    assert.equal(socket.readyState, 3);
    assert.equal(elements['history-body'].children.length, 1);
    assert.equal(elements['history-body'].children[0].children[0].children[1].textContent, 80);
});

test('pause waits for the viewer connection to reconnect', () => {
    const { elements, update, Client, Socket } = viewer();
    update();
    elements['play-btn'].onclick();
    Socket.last.onmessage({ data: JSON.stringify({ type: 'setup', player_id: 7 }) });
    Client.last.ws.readyState = 3;
    update({ player_id: 7, run_id: 1, control_mode: 'manual' });
    assert.equal(elements['play-btn'].disabled, true);
    Client.last.ws.readyState = 1;
    update({ player_id: 7, run_id: 1, control_mode: 'manual' });
    assert.equal(elements['play-btn'].disabled, false);
});

test('repeated game-over updates neither duplicate history nor cancel a new connection', () => {
    const { elements, update, Socket } = viewer();
    update({ run_id: 1, game_over: true });
    update({ run_id: 1, game_over: true });
    assert.equal(elements['history-body'].children.length, 1);
    elements['play-btn'].onclick();
    const socket = Socket.last;
    update({ run_id: 1, game_over: true });
    assert.equal(socket.readyState, 1);
});

test('live frames retain the Pause label node until its label changes', () => {
    const { elements, update, Socket } = viewer();
    update();
    elements['play-btn'].onclick();
    Socket.last.onmessage({ data: JSON.stringify({ type: 'setup', player_id: 7 }) });
    update({ player_id: 7, run_id: 1, control_mode: 'manual' });
    const writes = elements['play-btn'].textWrites;
    for (let frame = 0; frame < 60; frame++) update({ player_id: 7, run_id: 1, control_mode: 'manual', score: frame });
    assert.equal(elements['play-btn'].textWrites, writes);
});

test('custom agent selection closes the menu and lets Play launch the selected module', () => {
    const { elements, update, Client } = viewer();
    update();
    elements['agent-select'].onclick();
    const option = elements['agent-options'].children[1];
    option.focus();
    option.onclick({ detail: 1 });
    assert.equal(elements['agent-options'].hidden, true);
    assert.equal(elements['agent-select'].getAttribute('aria-expanded'), 'false');
    assert.equal(elements['agent-select'].value, 'random');
    elements['play-btn'].onclick();
    assert.equal(Client.last.actions.at(-1).action, 'play_automatic');
    assert.equal(Client.last.actions.at(-1).agent, 'random');
});

test('reference evaluation server exposes spectator controls only', () => {
    const { elements, update } = viewer();
    update({ ui_controls: false });
    assert.equal(elements['play-btn'].disabled, true);
    assert.equal(elements['reset-btn'].disabled, true);
});

test('agent startup cannot be double launched', () => {
    const { elements, update } = viewer();
    update({ automatic_pending: true, control_mode: 'automatic' });
    assert.equal(elements['play-btn'].disabled, true);
    assert.equal(elements['agent-select'].disabled, true);
});

test('automatic pause locks the selector until Reset and resumes the same run', () => {
    const { elements, update, Client } = viewer();
    update();
    elements['agent-options'].children[1].onclick({ detail: 1 });
    update({ player_id: 1, run_id: 2, control_mode: 'automatic', paused: true });
    assert.equal(elements['play-btn'].textContent, 'Resume game');
    assert.equal(elements['play-btn'].disabled, false);
    assert.equal(elements['agent-select'].disabled, true);
    assert.equal(elements['reset-btn'].disabled, false);
    elements['play-btn'].onclick();
    assert.equal(Client.last.actions.at(-1).action, 'resume_play');
});

test('optional wave settings show inputs, send values, and lock during play', () => {
    const { elements, update, Client } = viewer();
    update({ start_wave: 1, wave_cap: null });
    const startToggle = elements['start-wave-toggle'];
    const capToggle = elements['wave-cap-toggle'];
    const start = elements['wave-select'];
    const cap = elements['wave-cap'];
    assert.equal(start.hidden, true);
    assert.equal(cap.hidden, true);
    capToggle.checked = true;
    capToggle.onchange();
    assert.equal(cap.hidden, false);
    assert.equal(Client.last.actions.at(-1).cap, 100);
    cap.value = '25';
    cap.onchange();
    assert.equal(Client.last.actions.at(-1).cap, 25);
    startToggle.checked = true;
    startToggle.onchange();
    assert.equal(start.hidden, false);
    start.value = '10';
    start.onchange();
    assert.equal(Client.last.actions.at(-1).wave, 10);
    update({ start_wave: 10, wave_cap: 25, player_id: 1, control_mode: 'automatic' });
    assert.equal(startToggle.disabled, true);
    assert.equal(capToggle.disabled, true);
    update({ start_wave: 10, wave_cap: 25 });
    capToggle.checked = false;
    capToggle.onchange();
    assert.equal(cap.hidden, true);
    assert.equal(Client.last.actions.at(-1).cap, null);
    startToggle.checked = false;
    startToggle.onchange();
    assert.equal(start.hidden, true);
    assert.equal(Client.last.actions.at(-1).wave, 1);
});

test('history displays three runs per page and keeps older runs accessible', () => {
    const { elements, update } = viewer();
    for (let run = 1; run <= 4; run++) update({ run_id: run, game_over: true, score: run * 100 });
    const scores = () => elements['history-body'].children.map((item) => item.children[0].children[1].textContent);
    assert.deepEqual(scores(), [400, 300, 200]);
    assert.equal(elements['history-pages'].hidden, false);
    elements['history-older'].onclick();
    assert.deepEqual(scores(), [100]);
    elements['history-newer'].onclick();
    assert.deepEqual(scores(), [400, 300, 200]);
});

test('overlay message and legend follow the selected agent', () => {
    const { elements, update } = viewer();
    update({
        available_agents: [
            { id: 'random', name: 'Random agent' },
            { id: 'centroid', name: 'Centroid agent' },
        ],
    });
    assert.equal(elements['overlay-details'].hidden, true);
    assert.match(elements['overlay-state'].textContent, /Manual control/);
    elements['agent-options'].children[1].onclick({ detail: 1 });
    assert.match(elements['overlay-state'].textContent, /Random agent chooses/);
    elements['agent-options'].children[2].onclick({ detail: 1 });
    assert.equal(elements['overlay-details'].hidden, false);
    assert.equal(elements['overlay-state'].textContent, 'Start Centroid agent to see its overlay.');
    update({
        player_id: 1,
        control_mode: 'automatic',
        agent_name: 'Centroid agent',
        overlay: { holding: true, centroid_tolerance: 0.5, shoot_distance: 2 },
    });
    assert.equal(elements['overlay-state'].textContent, 'Holding during attack');
});

test('simple centroid overlay describes its own tracking', () => {
    const { elements, update } = viewer();
    const agents = [{ id: 'simple_centroid', name: 'Simple centroid agent' }];
    update({ available_agents: agents });
    elements['agent-options'].children[1].onclick({ detail: 1 });
    assert.equal(elements['overlay-centroid-label'].textContent, 'Unweighted centroid');
    update({
        available_agents: agents,
        player_id: 1,
        control_mode: 'automatic',
        agent_name: 'Simple centroid agent',
        overlay: { holding: true, centroid_tolerance: 0.5, shoot_distance: 1.9 },
    });
    assert.equal(elements['overlay-state'].textContent, 'Tracking during attack');
});

test('history survives reload, avoids duplicates, and distinguishes server restarts', () => {
    const storage = new Map();
    const first = viewer(storage);
    first.update({ server_instance_id: 'server-a', run_id: 1, game_over: true, score: 100 });
    const reloaded = viewer(storage);
    assert.equal(reloaded.elements['history-body'].children.length, 1);
    reloaded.update({ server_instance_id: 'server-a', run_id: 1, game_over: true, score: 100 });
    assert.equal(reloaded.elements['history-body'].children.length, 1);
    reloaded.update({ server_instance_id: 'server-b', run_id: 1, game_over: true, score: 200 });
    assert.equal(reloaded.elements['history-body'].children.length, 2);
});

test('difficulty is visible and recorded in session history', () => {
    const storage = new Map();
    const { elements, update } = viewer(storage);
    update({ difficulty: 'hard', run_id: 1, server_instance_id: 'hard-test', game_over: true });
    assert.equal(elements['version-label'].textContent, 'CUSTOM · HARD');
    const saved = JSON.parse(storage.get('space-invaders-session-history-v1'));
    assert.equal(saved[0].difficulty, 'Hard');
});
