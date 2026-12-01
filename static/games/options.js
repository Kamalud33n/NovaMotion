// Game options on the session page, built from the game's config_schema (game/*/worker.py).
//
// Field types:
//   "choice": one row of buttons.
//   "preset": one-click levels (e.g. Rehab Runner's Easy / Medium / Hard). Each option carries
//             `values` for the detailed fields; picking a level fills them in. Changing a detailed
//             field by hand turns the level into "custom".
// Fields with group "advanced" are tucked under a collapsed "Advanced settings" toggle.
const GAME_CFG_PREFIX = 'novamotion_game_cfg_';
const CUSTOM_LEVEL = 'custom';
let gameSchema = [];
let gameCfg = {};
let gameCfgId = null;
let gameAdvancedOpen = false;

function validGameValue(f, v) {
    return f.options.some(o => o.value === v) ? v : f.default;
}

const presetField = () => gameSchema.find(f => f.type === 'preset') || null;
const choiceFields = () => gameSchema.filter(f => f.type !== 'preset');

// The level whose values match the current detailed choices, else "custom".
function matchingLevel(pf) {
    const hit = pf.options.find(o => Object.entries(o.values || {}).every(([k, v]) => gameCfg[k] === v));
    return hit ? hit.value : CUSTOM_LEVEL;
}

function loadGameCfg(game) {
    gameCfgId = game.id;
    gameSchema = game.config_schema || [];
    gameAdvancedOpen = false;
    let saved = {};
    try { saved = JSON.parse(localStorage.getItem(GAME_CFG_PREFIX + game.id) || '{}'); } catch (e) { saved = {}; }
    gameCfg = {};
    choiceFields().forEach(f => { gameCfg[f.key] = validGameValue(f, saved[f.key]); });
    const pf = presetField();
    if (pf) {
        const hasSavedChoices = choiceFields().some(f => saved[f.key] !== undefined);
        if (!hasSavedChoices) applyLevel(pf, validGameValue(pf, saved[pf.key]));   // first use: default level
        else gameCfg[pf.key] = matchingLevel(pf);                                 // keep what was used last
    }
}

function applyLevel(pf, value) {
    const opt = pf.options.find(o => o.value === value);
    if (!opt) return;
    Object.entries(opt.values || {}).forEach(([k, v]) => { gameCfg[k] = v; });
    gameCfg[pf.key] = value;
}

function saveGameCfg() {
    try { localStorage.setItem(GAME_CFG_PREFIX + gameCfgId, JSON.stringify(gameCfg)); } catch (e) { /* storage unavailable */ }
}

function gameConfigValues() { return { ...gameCfg }; }

function setGameChoice(f, value) {
    if (typeof sessionActive !== 'undefined' && sessionActive) return;   // settings are fixed while a session runs
    gameCfg[f.key] = value;
    const pf = presetField();
    if (pf) gameCfg[pf.key] = matchingLevel(pf);
    saveGameCfg();
    renderGameOptions();
}

function setGameLevel(pf, value) {
    if (typeof sessionActive !== 'undefined' && sessionActive) return;   // settings are fixed while a session runs
    applyLevel(pf, value);
    saveGameCfg();
    renderGameOptions();
}

function mkEl(tag, cls, text) {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text != null) el.textContent = text;
    return el;
}

function mkButton(label, active, onClick) {
    const b = mkEl('button', 'dur-btn' + (active ? ' active' : ''), label);
    b.type = 'button';
    b.onclick = onClick;
    return b;
}

function renderChoiceField(f) {
    const g = mkEl('div', 'form-group');
    g.appendChild(mkEl('label', '', f.label));
    const sel = mkEl('div', 'duration-selector');
    f.options.forEach(o => sel.appendChild(mkButton(o.label, gameCfg[f.key] === o.value, () => setGameChoice(f, o.value))));
    g.appendChild(sel);
    return g;
}

// "Side-step only · Wide · Low · Small": what the current level means, under the level buttons.
function levelSummary() {
    return choiceFields()
        .map(f => (f.options.find(o => o.value === gameCfg[f.key]) || {}).label)
        .filter(Boolean)
        .map(l => l.replace(/\s*\(.*\)\s*$/, ''))
        .join(' · ');
}

function renderPresetField(pf) {
    const g = mkEl('div', 'form-group');
    g.appendChild(mkEl('label', '', pf.label));
    const sel = mkEl('div', 'duration-selector');
    pf.options.forEach(o => sel.appendChild(mkButton(o.label, gameCfg[pf.key] === o.value, () => setGameLevel(pf, o.value))));
    if (gameCfg[pf.key] === CUSTOM_LEVEL) {
        const c = mkEl('span', 'dur-btn active game-level-custom', 'Custom');
        c.title = 'Set by hand under Advanced settings';
        sel.appendChild(c);
    }
    g.appendChild(sel);
    g.appendChild(mkEl('div', 'game-level-summary', levelSummary()));
    return g;
}

function renderGameOptions() {
    const box = document.getElementById('gameOptions');
    if (!box) return;
    box.textContent = '';
    const pf = presetField();
    if (pf) box.appendChild(renderPresetField(pf));
    const main = choiceFields().filter(f => f.group !== 'advanced');
    const advanced = choiceFields().filter(f => f.group === 'advanced');
    main.forEach(f => box.appendChild(renderChoiceField(f)));
    if (!advanced.length) return;

    const toggle = mkEl('button', 'game-adv-toggle' + (gameAdvancedOpen ? ' open' : ''),
                        (gameAdvancedOpen ? '▾ ' : '▸ ') + 'Advanced settings');
    toggle.type = 'button';
    toggle.setAttribute('aria-expanded', String(gameAdvancedOpen));
    toggle.onclick = () => { gameAdvancedOpen = !gameAdvancedOpen; renderGameOptions(); };
    box.appendChild(toggle);
    if (!gameAdvancedOpen) return;
    const adv = mkEl('div', 'game-adv-box');
    advanced.forEach(f => adv.appendChild(renderChoiceField(f)));
    box.appendChild(adv);
}
