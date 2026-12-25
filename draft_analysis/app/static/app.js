'use strict';

const $ = selector => document.querySelector(selector);
const safe = value => String(value).replaceAll('&', '&amp;').replaceAll('"', '&quot;')
  .replaceAll('<', '&lt;').replaceAll('>', '&gt;');
const cap = s => s[0].toUpperCase() + s.slice(1);
const opposite = side => side === 'blue' ? 'red' : 'blue';
const roles = {top:'Top', jng:'Jungle', mid:'Mid', bot:'Bot', sup:'Support'};
const paths = {
  search:'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0m-2 5 6 6',
  trophy:'M6 3h12v6a6 6 0 0 1-12 0zM6 5H2q0 6 4 6M18 5h4q0 6-4 6M12 15v5m-5 1h10',
  swords:'M3 3l5 1 12 13-3 3L4 8zM14 20l6-6m-2 4 3 3M15 8l3-4 3-1-1 4-3 3M8 14l-4 4 2 2 4-4M4 14l6 6m-4-2-3 3',
  ban:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M6 6l12 12',
  check:'M5 12l5 5L20 6', x:'M5 5l14 14M5 19 19 5',
  next:'M9 6l6 6-6 6', back:'M15 6l-6 6 6 6',
  start:'M6 5v14M18 6l-6 6 6 6', end:'M18 5v14M6 6l6 6-6 6',
  eye:'M2 12q10-16 20 0-10 16-20 0M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  hidden:'M3 3l18 18M8 5q8-3 14 7l-3 4M5 8l-3 4q6 10 14 7',
  lock:'M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0v3m-4 5v2',
  group:'M3 4h7v6H3zm11 0h7v6h-7zM3 14h7v6H3zm11 0h7v6h-7z',
  info:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 11v5m0-9v.3',
  undo:'M9 4 3 10l6 6M3 10h11q7 0 7 7v2',
  reset:'M3 4v6h6M4 9a8.5 8.5 0 1 1 .5 8',
  branch:'M6 3v13m0 0a2.5 2.5 0 1 1 0 5 2.5 2.5 0 1 1 0-5m0 0q0-5 6-5t6-7m-4 3 4-4 4 4',
  chart:'M2 18l7-7 5 4 8-10M16 5h6v6',
  pulse:'M2 12h5l3-8 4 16 3-8h5',
  right:'M3 12h18m-7-7 7 7-7 7',
  warn:'M12 3 1.5 21h21zM12 10v4m0 3v.2'
};
const glyphs = {
  top:'M2 2h20l-5 5H7v10l-5 5zM10 10h4v4h-4zM9 22l3-3h7v-7l3-3v13z',
  jng:'M1 6l6 5 3 6L5 1l7 8 2 8-2 6-6-4zM13 8l6-7-4 12zM16 13l7-7-5 13-4 3z',
  mid:'M2 2h12l-3 3H5v6l-3 3zM2 18 18 2h4v4L6 22H2zM10 22l3-3h6v-6l3-3v12z',
  bot:'M22 22H2l5-5h10V7l5-5zM10 10h4v4h-4zM15 2l-3 3H5v7l-3 3V2z',
  sup:'M8 3h8l-4 5zM0 6l10 3-3 7-2-4H3zM24 6 14 9l3 7 2-4h2zM12 10l3 9-3 4-3-4z',
  crest:'M12 1 3 5v7l3 7 4 3v-8l-4-4 5 2 1-6 1 6 5-2-4 4v8l4-3 3-7V5z'
};
function icon(name, size=18) {
  const style = glyphs[name] ? 'fill="currentColor"' :
    'fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"';
  return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" aria-hidden="true" ${style}><path d="${glyphs[name] || paths[name]}"/></svg>`;
}
document.querySelectorAll('[data-icon]').forEach(el => el.innerHTML = icon(el.dataset.icon));
for (const [action, name] of [['pro','trophy'], ['own','swords'], ['review','hidden']]) {
  $(`[data-do="${action}"]`).insertAdjacentHTML('afterbegin', icon(name));
}

let catalog, champions, pro, branch, draft;
let own = {first:'blue', fearless:[], moves:[], step:0};
let role = '', grouped = false, blind = false, revealed = false;
const replay = () => draft === pro;
const step = () => draft.step;
const done = () => step() === catalog.order.length;
const visible = () => !blind || revealed;
const current = () => turns()[step()];
function turns() {
  const counters = {};
  return catalog.order.map(({team,kind}, i) => {
    const side = team === 'F' ? draft.first : opposite(draft.first);
    const key = side + kind;
    const number = counters[key] = (counters[key] || 0) + 1;
    return {i, side, kind, number, code:cap(side)[0] + number};
  });
}
const picture = name => champions.has(name) ?
  `<img alt="" draggable="false" src="${safe(champions.get(name).portrait)}">` : icon('ban');
const dateText = date => new Date(date + 'T12:00:00').toLocaleDateString('en-US', {month:'short', day:'numeric', year:'numeric'});
const league = g => g.league === 'WLDs' ? 'Worlds' : safe(g.league);
const titleAttr = s => `aria-label="${safe(s)}" title="${safe(s)}"`;
const disabled = condition => condition ? 'disabled' : '';
const label = a => a?.label ? `<small class="alert" title="Low means little pro data, possibly good. Rare means pros rarely picked or banned it in this role in the last 90 days.">${safe(a.label)}</small>` : '';

async function api(url, body) {
  const res = await fetch('/api/' + url, body ? {
    method:'POST', headers:{'Content-Type':'application/json'}, body
  } : {});
  const data = await res.json();
  if (!res.ok) throw Error(data.error || 'Request failed');
  return data;
}

// Only one request can use the engine. Recompute the queue after each response
// so a jump, undo, game change or branch always takes priority over prefetch.
const cache = new Map(), failures = new Map(), historyPoints = new Map();
let busy = false, started;
function requestKey(i, compare=replay()) {
  const {first, moves, fearless, row} = draft;
  const q = {first, moves:moves.slice(0,i), fearless};
  if (row != null) q.game = row;
  if (compare && i < moves.length) q.actual = moves[i];
  return JSON.stringify(q);
}
const answer = (i=step()) => cache.get(requestKey(i));
async function evaluate() {
  if (busy || draft.review) return;  // a blind review must not show or fetch the tool's view
  const i = step();
  const queue = [i];
  if (i < draft.moves.length) queue.push(i+1);
  // Then fill in the chart: earlier steps skipped by a jump or fast stepping, the slow second bans last.
  const slow = n => catalog.order[n].kind==='ban' && n>=12;
  const skipped = Array.from({length:i},(_,n)=>i-1-n).filter(n => !historyPoints.has(requestKey(n,false)))
    .sort((a,b) => slow(a)-slow(b));
  const target = [...queue.filter(n => !answer(n)), ...skipped].find(n => !failures.has(requestKey(n)));
  if (target == null) return;
  const key = requestKey(target);
  // A branch has the same history as the replay until the first change.
  const position = requestKey(target,false);
  busy = true;
  try {
    const result = await api('evaluate',key);
    cache.set(key,result);
    historyPoints.set(position,{blue_win:result.blue_win,quality:result.quality});
  } catch (error) {
    failures.set(key,error.message);
  } finally {
    busy = false;
  }
  if (key === requestKey(step())) {
    renderResults();
  } else {
    renderChart();
  }
  if (!failures.has(requestKey(step()))) evaluate();
}

function setDraft(next, i=next.step) {
  draft = next;
  draft.step = i;
  revealed = false;
  started = Date.now();
  renderHeader();
  renderTransport();
  $('main').classList.toggle('reviewing', !!draft.review);
  if (draft.review) {
    hideTip();
    renderReview();
  } else {
    renderResults();
    renderPool();
  }
  $('#announce').textContent = done() ? 'Draft complete' :
    `Step ${i+1}. ${cap(current().side)} ${current().kind}.`;
  evaluate();
}
function go(i) {
  if (i >= 0 && i <= draft.moves.length) setDraft(draft,i);
}
function play(name) {
  if (done() || (!name && current().kind !== 'ban')) return;
  const i = step();
  if (name && (draft.fearless.includes(name) || draft.moves.slice(0,i).includes(name))) return;
  if (replay()) {
    branch = {...pro, origin:i};
    draft = branch;
  }
  draft.moves = [...draft.moves.slice(0,i), name];
  $('#filter').value = '';
  $('#grid').scrollTop = 0;
  go(i+1);
}

function renderHeader() {
  const manual = draft === own;
  $('[data-do="pro"]').setAttribute('aria-pressed', !manual && !draft.review);
  $('[data-do="review"]').setAttribute('aria-pressed', !!draft.review);
  $('[data-do="own"]').setAttribute('aria-pressed', manual);
  $('#context').innerHTML = draft.review ? `
    <span>Patch ${safe(draft.review.patch)}</span><span class="divider"></span>
    <b>${review.positions.filter(p=>p.answered).length} of ${review.positions.length} answered</b>` : manual ? `
    <span>Patch ${safe(catalog.patch)}</span><span class="divider"></span>
    First pick <div class="switch">${['blue','red'].map(s =>
      `<button data-do="first" data-val="${s}" class="${s}" aria-pressed="${draft.first === s}" ${disabled(draft.moves.length)}>${cap(s)}</button>`).join('')}</div>
    <button class="btn" data-do="reset" ${disabled(!own.moves.length)}>${icon('reset',16)}Reset</button>` :
    `<b>${league(pro)}</b><span>Game ${pro.game}</span><span class="divider"></span>
    <span>${dateText(pro.date)}</span><span>Patch ${safe(pro.patch)}</span>
    <button class="btn" data-do="find">${icon('search',17)}Find game</button>`;
}
function turnLabel({i,side,kind,number}) {
  const played = i < step() || (replay() && i === step() && visible());
  return `Step ${i+1}, ${side} ${kind} ${number}` + (played ? ', ' + (draft.moves[i] || 'no ban') : '');
}
function renderTransport() {
  if (draft.review) return renderReviewTransport();
  const i = step(), t = current(), manual = !replay();
  const jump = (to, glyph, name, cls='', content=icon(glyph)) =>
    `<button class="btn ${cls}" data-do="go" data-val="${to}" ${titleAttr(name)}
      ${disabled(to<0 || to===i || to>draft.moves.length)}>${content}</button>`;
  $('#transport').innerHTML = `
    <div class="turn">
      <h1 class="${t?.side || ''}">${t ? icon(t.kind === 'ban'?'ban':'swords',22)+cap(t.side)+' '+t.kind : icon('check',22)+'Complete'}</h1>
      <span>${t ? 'Step '+(i+1)+' of 20' : '20 of 20'}</span>
    </div>
    <div class="track">${turns().map(u => `
      <button data-do="go" data-val="${u.i}" class="${u.side} ${u.i<i?'past':''} ${u.i===i?'now':''}"
        ${titleAttr(turnLabel(u))} ${disabled(u.i>draft.moves.length)}><i></i></button>`).join('')}
    </div>
    <div class="controls">
      ${draft===branch?`<button class="btn primary" data-do="return">${icon('undo',16)}Back to pro draft</button>`:''}
      ${manual ? `<button class="btn" data-do="undo" ${disabled(!i)}>${icon('undo',16)}Undo</button>` :
        jump(0,'start','First move')+jump(i-1,'back','Previous move (←)','',icon('back')+'Back')}
      ${!manual || i<draft.moves.length ? jump(i+1,'next','Next move (→)','primary','Next'+icon('next')) : ''}
      ${!manual ? jump(20,'end','Final summary') : ''}
    </div>`;
}

function lineupEntry(name) {
  for (const lane of answer()?.lineup || []) {
    for (const side of ['blue','red']) {
      if (lane[side]?.champion === name) return {...lane[side], role:lane.role, side};
    }
  }
}
// A flex pick has several until its team settles them; a complete draft has one each.
const possibleRoles = (name, a) => (draft.review || answer())?.possible_roles?.[name] || (a ? [a.role] : []);
const roleTags = list => list.length===5 ? 'Any role' :  // no pro games to tell from
  list.map(r=>`<span title="${roles[r]}">${icon(r,13)}${list.length<3?roles[r]:''}</span>`).join('');
// Roles played in SoloQ that the tool doesn't allow
const soloqTags = list => list?.length ? `<span class="soloq" title="Also played in SoloQ: ${list.map(r=>roles[r]).join(', ')}. The tool doesn’t consider it.">SoloQ ${list.map(r=>icon(r,13)).join('')}</span>` : '';
const odd = name => answer()?.odd_picks?.includes(name);
function slot(t) {
  const {i,code,kind} = t, active = i === step(), past = i < step();
  const name = draft.moves[i], pick = kind === 'pick';
  const a = past && pick && lineupEntry(name);
  const attrs = `data-do="go" data-val="${i}" ${titleAttr(turnLabel(t))} ${disabled(draft.review || i>draft.moves.length)}`;
  if (!pick) return `<button ${attrs} class="ban ${active?'active':''} ${past?name?'taken':'pass':''}">
    ${past ? (name ? picture(name) : 'Pass') : icon('ban',16)}</button>`;
  return `<button ${attrs} class="pick ${active?'active':''} ${past?'taken':''}">
    <b>${code}</b>
    ${past ? `<span class="pick-img">${picture(name)}</span>
      <span class="pick-copy"><strong>${safe(name)}</strong>
      <small>${roleTags(possibleRoles(name,a)) || '…'}${soloqTags((draft.review || answer())?.soloq_roles?.[name])}${odd(name)?'<em>Odd role</em>':''}</small></span>`
      : active ? `<span>${icon('swords',17)}Picking</span>` : icon('crest',27)}
    </button>`;
}
function renderBoard() {
  $('#board').innerHTML = ['blue','red'].map(side => {
    const team = turns().filter(t => t.side===side);
    const name = draft[side] || cap(side)+' team';
    return `<div class="team ${side}">
      <div class="team-name"><div>${cap(side)} side ${side===draft.first?'<span>First pick</span>':''}</div>
        <h2 title="${safe(name)}">${safe(name)}</h2></div>
      <div class="bans">${team.filter(t => t.kind==='ban').map(slot).join('')}</div>
      <div class="picks">${team.filter(t => t.kind==='pick').map(slot).join('')}</div>
      </div>`;
  }).join('');
}

const approx = (n, rough) => rough ? '≈'+Math.round(n) : n.toFixed(1);
function renderChart() {
  const data = Array.from({length:step()+1},(_,i)=>historyPoints.get(requestKey(i,false)));
  const result = answer(), win = result?.blue_win;
  const range = Math.max(10, ...data.map(d=> Math.ceil(Math.abs((d?.blue_win??50)-50)/5)*5));
  const y = p => 44 - (p-50)/range*38;
  let graph = '', before;
  data.forEach((d,i) => {
    if (!d) return;
    const x = i*20, h = y(d.blue_win);
    const active = i===step();
    if (before) {  // the last known point, also across steps still being evaluated
      graph += `<path d="M${before} L${x} ${h}V88H${before[0]}Z" fill="url(#shade)"/>
        <path d="M${before} L${x} ${h}" stroke="var(--blue)" stroke-width="2"/>`;
    }
    before = [x,h];
    if (active) graph += `<path d="M${x} 0V88" stroke="var(--blue)" stroke-dasharray="3 3"/>`;
    graph += `<circle cx="${x}" cy="${h}" r="${active?5:3}" fill="${active?'white':'var(--blue)'}">
      <title>After ${i} moves · ${approx(d.blue_win,d.quality==='rough')}%</title></circle>`;
  });
  $('#chart').innerHTML = `
    <div class="between"><h2>${icon('chart')}Blue win%</h2><b>${result?approx(win,result.quality==='rough')+'%':'—'}</b></div>
    <div class="plot">
      <span>50%</span>
      <svg viewBox="0 0 400 88" preserveAspectRatio="none" role="img" aria-label="Blue win% after each evaluated move">
        <defs><linearGradient id="shade" x2="0" y2="1"><stop stop-color="#459aff" stop-opacity=".38"/><stop offset="1" stop-color="#459aff" stop-opacity="0"/></linearGradient></defs>
        <path d="M0 44H400" stroke="#515b73" stroke-dasharray="4 4"/>
        <path d="M0 0V88M100 0V88M200 0V88M300 0V88M400 0V88" stroke="#ffffff11"/>
        ${graph}
      </svg>
      <div>${[0,5,10,15,20].map(n=>`<span>${n}</span>`).join('')}</div>
    </div>
    <p>Assumes equal teams and perfect drafting from here. ${step()>6 ? 'Steps 7–12 are mostly a choice of style, so a dip there isn’t necessarily a mistake.' :
      'Actual match odds depend on team strength.'}</p>`;
}

function renderPool() {
  $('#locks').innerHTML = icon('lock',15)+'Fearless · '+draft.fearless.length;
  $('#locks').title = draft===own?'Set Fearless lock-outs':'View Fearless lock-outs';
  $('#pool-action').innerHTML = done() ? 'Draft complete' :
    `<span>${replay()?icon('branch',16)+'Try another '+current().kind : icon('right',16)+'Choose a champion to '+current().kind}</span>
    ${current().kind==='ban' ? '<button data-do="pass" class="btn">No ban</button>':''}`;
  renderGrid();
}
const normalize = s => s.toLowerCase().replace(/[^\p{L}\d]/gu,'');
function renderGrid() {
  hideTip();
  const filter = normalize($('#filter').value), cls = $('#classes').value;
  const gone = new Map(draft.fearless.map(n=>[n,'locked']));
  draft.moves.slice(0,step()).forEach((name,i) => gone.set(name,catalog.order[i].kind==='pick'?'picked':'banned'));
  const items = catalog.champions.filter(c => (!role || c.roles.includes(role)) &&
    (!cls || c.classes.includes(cls)) && normalize(c.name).includes(filter));
  $('#count').textContent = items.length;
  const cell = c => {
    const status = gone.get(c.name);
    const caption = [c.name, status, c.roles.map(r=>roles[r]).join(', '), c.classes.join(', ')].filter(Boolean).join(' · ');
    return `<button class="champ ${status||''}" data-do="play" data-val="${safe(c.name)}" ${status||done()?titleAttr(caption)+' disabled':`aria-label="${safe(caption)}" aria-describedby="tip"`}>
      <span>${picture(c.name)}${status?icon({locked:'lock',picked:'check',banned:'ban'}[status],21):''}</span>
      <div>${safe(c.name)}</div></button>`;
  };
  const groups = grouped ? Object.groupBy(items,c=>c.classes[0]) : {'':items};
  $('#grid').innerHTML = items.length ? Object.keys(groups).sort().map(name =>
    `${name?`<h3>${safe(name)}</h3>`:''}<div class="tiles">${groups[name].map(cell).join('')}</div>`
  ).join('') : '<div class="empty">No champions found<button class="btn" data-do="clear">Clear filters</button></div>';
}
function filterGrid() {
  $('#roles').innerHTML = ['',...catalog.roles].map(r =>
    `<button ${titleAttr(roles[r]||'All roles')} data-do="role" data-val="${r}" aria-pressed="${r===role}">${r?icon(r,19):'All'}</button>`).join('');
  $('#group').setAttribute('aria-pressed',grouped);
  $('#group').title = grouped?'Stop grouping by class':'Group by class';
  $('#grid').scrollTop = 0;
  renderGrid();
}
$('#filter').oninput = $('#classes').onchange = filterGrid;

function point(n) {
  if (n==null) return '<span class="na">—</span>';
  const sign = Math.abs(n)<.05 ? '' : n<0 ? '−' : '+';
  return `<span class="${sign==='+'?'pos':sign?'neg':''}">${sign}${Math.abs(n).toFixed(1)}</span>`;
}
function parts(a) {
  return `<span title="Champion rating">${point(a.rating)}</span>
    <span title="${a.lane_vs?'vs '+safe(a.lane_vs):'Lane matchup'}">${point(a.lane)}</span>
    <span title="${a.duo_with?'with '+safe(a.duo_with):'Bot and support duo'}">${point(a.duo)}</span>
    <span title="Fit with teammates and into enemies in other lanes">${point(a.themes)}</span>`;
}
// Last four picks only: is the best pick really better than this one? Win% gaps are often smaller than their uncertainty.
const tied = (r, group) => Object.values(r.pool).filter(x=>x.group===group).length;
function certainty(name) {
  const r = answer(), x = r?.pool?.[name];
  if (x?.group==null) return '';
  const best = Object.entries(r.pool).reduce((a,b)=>b[1].beaten<a[1].beaten?b:a)[0], others = tied(r,1)-1;
  if (name===best) return others ? `Highest estimate, tied with ${others} other${others>1?'s':''}` : 'Clearly the best pick';
  const percent = Math.round(100*x.beaten), chance = `${percent>99?'over 99':percent}% chance ${safe(best)} is better`;
  return x.group===1 ? `Tied for best (${chance})` : cap(chance);
}

// Early picks: where a pick leads, instead of how much better it is
const directions = {with:'Goes well with', 'good into':'Good into', 'bad into':'Bad into'};
const outlook = (name, role) => {
  const all = answer()?.pool?.[name]?.roles || [];
  return (all.find(o=>o.role===role) || all[0])?.outlook;
};
const leads = o => o ? Object.entries(directions).filter(([k])=>o[k].length)
  .map(([k,text])=>`<div class="lead"><span>${text}</span> ${o[k].map(safe).join(', ')}</div>`).join('') : '';
const standout = name => answer()?.pool?.[name]?.standout ? '<em class="standout" title="The tool rates it at least 2 win% points, and it was picked or banned in at least 60% of pro drafts in the 90 days before.">Clearly strong</em>' : '';

// Hover card for a champion in the pool or the analysis: the analysis in small, one line per role it could play.
let tipFor;
function showTip(button) {
  tipFor = button;
  const name = button.dataset.name || button.dataset.val, r = answer(), a = r?.pool?.[name];
  const tip = $('#tip'), t = current();
  const classes = champions.get(name).classes.join(', ');
  let body;
  if (!a) {
    body = `<p>${failures.has(requestKey(step()))?'Evaluation failed':'Evaluating draft…'}</p>`;
  } else if (!a.roles.length) {
    body = '<p class="alert">No open role the model supports.</p>';
  } else {
    body = `<div class="tip-row tip-head"><span>${t.kind==='ban'?'Denied to '+cap(opposite(t.side)):'Role'}</span><span>Rating</span><span>Lane</span><span>Duo</span><span>Themes</span></div>
      ${a.roles.map(o => {
        const context = [o.lane_vs && 'vs '+safe(o.lane_vs), o.duo_with && 'with '+safe(o.duo_with)].filter(Boolean).join(' · ');
        return `<div class="tip-row"><span><b>${icon(o.role,14)}${roles[o.role]}</b>
          ${context?`<small>${context}</small>`:''}${label(o)}</span>${parts(o)}
          ${reasons(o)?`<div class="why">${reasons(o)}</div>`:''}${o.outlook?`<div class="leads">${leads(o.outlook)}</div>`:''}</div>`;
      }).join('')}`;
  }
  tip.className = t.side;
  tip.innerHTML = `<div class="between"><div><strong>${safe(name)}</strong><small>${safe(classes)}</small></div>
    ${r?.options?standout(name):a?.win!=null?`<div class="tip-win"><b>${approx(a.win,r.quality==='rough')}%</b><small>${cap(t.side)} win% if ${t.kind==='ban'?'banned':'picked'}</small></div>`:''}
    </div>${body}${a?.roles.length && certainty(name)?`<p class="sure">${certainty(name)}</p>`:''}`;
  tip.hidden = false;
  // Left of an analysis row if it fits. Otherwise below, or above when there is no room, and inside its own panel.
  const at = button.getBoundingClientRect(), {offsetWidth:w, offsetHeight:h} = tip, gap = 8;
  const box = button.closest('.panel').getBoundingClientRect();
  if (button.dataset.name && at.left-w-gap >= gap) {
    tip.style.left = at.left-w-gap+'px';
    tip.style.top = Math.max(gap, Math.min(at.top, innerHeight-h-gap))+'px';
    return;
  }
  tip.style.left = Math.max(box.left+gap, Math.min(at.left+at.width/2-w/2, box.right-w-gap))+'px';
  tip.style.top = (at.bottom+gap+h<=innerHeight ? at.bottom+gap : Math.max(gap, at.top-gap-h))+'px';
}
function hideTip() {
  tipFor = null;
  $('#tip').hidden = true;
}
const tipTarget = e => e.target.closest?.('#grid .champ:enabled, #analysis [data-name]');
for (const area of [$('#grid'), $('#analysis')]) {
  area.addEventListener('mouseover', e=>{
    const b = tipTarget(e);
    if (b && b!==tipFor) showTip(b);
  });
  area.addEventListener('mouseout', e=>{
    if (tipFor && !tipFor.contains(e.relatedTarget)) hideTip();
  });
  area.addEventListener('focusin', e=>{
    const b = tipTarget(e);
    if (b?.matches(':focus-visible')) showTip(b);
  });
  area.addEventListener('focusout', hideTip);
  area.addEventListener('scroll', hideTip, true);
}

// The biggest reasons behind a pick's themes, leaving out those that round to nothing
const reasons = a => (a.why||[]).filter(w=>Math.abs(w.points)>=.05)
  .map(w=>`<span class="reason">${point(w.points)} ${w.how} ${safe(w.champion)}</span>`).join('');
function warning(result) {
  const names = result.odd_picks || [];
  return names.length ? `<p class="warning">${icon('warn',15)} Odd role for ${names.map(safe).join(', ')}. Win% ignores how unusual this is.</p>` : '';
}
const named = a => a.champion ? `data-name="${safe(a.champion)}" aria-describedby="tip"` : '';
function actualCard(result, rough) {
  const a = result.actual;
  if (!a) return '';
  if (!visible()) return `<div class="conceal">${icon('hidden',21)}Pro move hidden
    <button class="btn" data-do="reveal">Reveal move</button></div>`;
  if (result.options) return `<button class="actual" data-do="detail" data-val="actual" ${named(a)}>
    <span class="actual-top"><span class="photo">${picture(a.champion)}</span>
    <span class="player"><small>Pro pick</small><strong>${safe(a.champion)}</strong>${standout(a.champion)}${label(a)}</span>
    <span class="metric"><small>Role</small><b>${roles[a.role]}</b></span></span>
    ${a.odd_role?'<p>No open role the model supports.</p>':led(result)?`<span class="leads">${leads(outlook(a.champion,a.role))}</span>`:''}
    </button>`;
  const threshold = rough ? 0.5 : 0.05;
  const cost = Math.abs(a.cost)<threshold ? (rough ? '≈0 points' : '0.0 points') : a.cost<0 ? 'Ahead' :
    approx(a.cost,rough)+(rough && Math.round(a.cost)===1 ? ' point':' points');
  const rank = a.rank>result.considered ? '> '+result.considered :
    `${rough?'':'#'}${a.rank}<small> / ${result.considered}</small>`;
  return `<button class="actual" data-do="detail" data-val="actual" ${named(a)}>
    <span class="actual-top"><span class="photo">${picture(a.champion)}</span>
    <span class="player">
      <small>Pro ${result.kind}</small>
      <strong>${safe(a.champion || 'No ban')}</strong>${label(a)}
    </span>
    ${a.odd_role?'<span class="alert">Odd role</span>':`
      <span class="metric"><small>Cost</small><b class="${a.cost >= threshold?'neg':'pos'}">${cost}</b></span>
      <span class="metric"><small>${rough?'Sample rank':'Rank'}</small><b>${rank}</b></span>`}
    </span>
    ${a.odd_role?'<p>No open role the model supports. Win% and cost are unreliable.</p>':`
      <span class="actual-bottom">
        <span>${a.role ? icon(a.role,14)+roles[a.role] : 'Pass'}</span>
        ${a.champion ? `<span>Rating ${point(a.rating)}</span><span>Lane ${point(a.lane)}</span><span>Duo ${point(a.duo)}</span><span>Themes ${point(a.themes)}</span>`:''}
        <b>${approx(a.win,rough)}%</b>
      </span>
      ${certainty(a.champion)?`<span class="sure">${certainty(a.champion)}</span>`:''}`}
    </button>`;
}
function row(a, index, rough, summary=false) {
  const name = safe(a.champion || 'No ban');
  const oddRole = summary && odd(a.champion);
  const flex = summary ? possibleRoles(a.champion,a).filter(r=>r!==a.role) : [];
  const roleIcon = a.role ? `<span class="role-icon" title="${roles[a.role]}">${icon(a.role,14)}</span>` : '';
  return `<button class="data-row ${summary?'summary-row':''}" data-do="detail" data-val="${summary?name:index}" ${summary?'':named(a)}>
    <span class="candidate">
      ${rough || summary || answer().kind==='pick' ? '' : `<span class="rank">${index+1}</span>`}
      <span class="photo">${picture(a.champion)}${roleIcon}</span>
      <span class="player"><strong>${name}</strong>${flex.length?`<small class="flex">or ${flex.map(r=>roles[r]).join(', ')}</small>`:''}${oddRole?'<small class="alert">Odd role</small>':''}${label(a)}</span>
    </span>
    ${parts(a)}
    ${summary ? '' : `<b>${approx(a.win,rough)}%</b>`}
  </button>`;
}
function suggestionRows(r, rough) {
  const list = r.suggestions.map((a,i)=>({a,i}));
  if (r.kind==='ban') return list.map(({a,i})=>row(a,i,rough)).join('');
  return Object.entries(Object.groupBy(list,({a})=>r.pool[a.champion].group)).map(([g,shown])=>{
    const size = tied(r,+g);
    const title = g==='1' ? (size>1?'Tied for best':'Best') : g==='2' ? 'Next group' : 'Group '+g;
    return `<h4>${title}${size>shown.length?`<span>${shown.length} of ${size} shown</span>`:''}</h4>`+
      shown.map(({a,i})=>row(a,i,rough)).join('');
  }).join('');
}
// Early picks: grouped by role and alphabetical, so that the order doesn't look like a ranking
const led = r => r.options.some(n=>leads(r.pool[n].roles[0].outlook));  // games before 2025 have no matchup data
function optionRows(r) {
  const faces = list => `<span class="faces" role="img" aria-label="${list.map(safe).join(', ') || 'None'}">${list.map(n=>`<span class="photo" title="${safe(n)}">${picture(n)}</span>`).join('') || '—'}</span>`;
  const role = n => r.pool[n].roles[0].role;
  return Object.entries(Object.groupBy(r.options,role)).map(([group,names])=>`<h4>${roles[group]}</h4>`+names.map(n=>{
    const o = r.pool[n].roles[0];
    return `<button class="data-row option-row${led(r)?'':' alone'}" data-do="detail" data-val="option:${safe(n)}" ${named({champion:n})}>
      <span class="candidate"><span class="photo">${picture(n)}</span>
        <span class="player"><strong>${safe(n)}</strong>${standout(n)}${visible()&&r.actual?.champion===n?'<small class="flex">Pro’s pick</small>':''}${label(o)}</span></span>
      ${led(r)?Object.keys(directions).map(k=>faces(o.outlook[k])).join(''):''}</button>`;
  }).join('')).join('');
}
function headings(first, last) {
  return `<div class="headings data-row ${!last?'summary-row':''}">
    <span>${first}</span><span>Rating</span><span>Lane</span><span>Duo</span><span>Themes</span>${last?`<span>${last}</span>`:''}
  </div>`;
}
function summary(result) {
  const win = result.blue_win;
  return `<div class="outcome"><div class="between"><b class="blue">Blue ${win.toFixed(1)}%</b>
    <b class="red">${(100-win).toFixed(1)}% Red</b></div>
    <div class="meter"><div style="width:${win}%"></div></div>
    <p>Blue side advantage ${point(result.side_points)} points${replay()?' · Match winner '+cap(pro.winner):''}</p></div>
    ${warning(result)}
    <div class="table">
      ${['blue','red'].map(s=>headings(`<b class="${s}">${cap(s)} lineup</b>`)+
        result.lineup.map(l=>l[s]?row({...l[s],role:l.role},null,false,true):'').join('')).join('')}
      <p>Values are approximate win% points. Lanes, duos and themes show for both champions involved, so count each once.</p>
    </div>`;
}
function renderResults() {
  const focus = document.activeElement;
  const refocus = $('#board').contains(focus) || $('#analysis').contains(focus);
  renderBoard();
  renderChart();
  const r = answer(), error = failures.get(requestKey(step()));
  const rough = r?.quality==='rough';
  const header = `<div class="between analysis-head">
    <h2>${icon('pulse',21)}${done()?'Draft summary':'Analysis'}</h2>
    ${replay()&&!done()?`<button data-do="blind" class="quiet">${icon(blind?'hidden':'eye',16)}${blind?'Show moves':'Hide moves'}</button>`:''}
    <button class="quiet" data-do="help" ${titleAttr('How to read the analysis')}>${icon('info')}</button>
  </div>`;
  let body;
  if (error) {
    body = `<div class="empty">${icon('warn',26)}<b>Evaluation failed</b>${safe(error)}<button class="btn" data-do="retry">Retry</button></div>`;
  } else if (!r) {
    body = `<div class="empty"><span class="spinner"></span><b>Evaluating draft…</b><p id="elapsed"></p></div>`;
  } else if (r.complete) {
    body = summary(r);
  } else if (r.options) {
    const strong = r.options.filter(n=>r.pool[n].standout);
    body = `${actualCard(r,rough)}
      ${warning(r)}
      <div class="recommend"><h3>Good options</h3><button data-do="lineup" class="quiet">Lineup ${icon('next',15)}</button></div>
      <p class="caption">${strong.length?`<b class="standout">${strong.map(safe).join(' and ')} ${strong.length>1?'are':'is'} clearly strong in this meta.</b> `:''}In no order. Early picks are mostly a choice of style and depend on the meta.${led(r)?'':' There’s no matchup data for this game’s period.'}</p>
      ${led(r)?`<div class="headings data-row option-row"><span>Champion</span>${Object.values(directions).map(text=>`<span>${text}</span>`).join('')}</div>`:''}
      <div class="table unordered">${optionRows(r)}</div>`;
  } else {
    body = `${actualCard(r,rough)}
      ${warning(r)}
      <div class="recommend"><h3>${rough?'Shortlist':'Suggestions'}</h3>
        <span class="quality ${rough?'rough':''}">${cap(r.quality)}</span>
        <button data-do="lineup" class="quiet">Lineup ${icon('next',15)}</button>
      </div>
      <p class="caption">${rough?'Unranked · Estimates only. ':''}${r.kind==='ban'?cap(opposite(r.side))+'’s denied value':'Value'} in win% points.</p>
      ${headings('Champion',cap(r.side)+' win%')}
      <div class="table">${suggestionRows(r,rough)}</div>`;
  }
  $('#analysis').innerHTML = header+body;
  if (tipFor) tipFor.isConnected ? showTip(tipFor) : hideTip();
  if (refocus) {
    const restored =
      Array.from(document.querySelectorAll('#analysis button,#board button'))
        .find(el=>el.dataset.do===focus.dataset.do && el.dataset.val===focus.dataset.val);
    (restored || $('[data-do="blind"]') || $('[data-do="help"]')).focus({preventScroll:true});
  }
}
setInterval(()=>{
  const el = $('#elapsed'), s = Math.floor((Date.now()-started)/1000);
  if (el && s>=2) el.textContent = `${s}s elapsed. Second-phase bans can take longer. You can keep stepping through the draft.`;
},500);


const modal = $('#modal');
function show(title, html, type='') {
  $('#modal-heading').textContent = title;
  modal.className = type;
  $('#content').innerHTML = html;
  if (!modal.open) modal.showModal();
  ($('#content input') || $('[data-do="close"]')).focus();
}
function detail(id) {
  const r = answer(), option = id.startsWith('option:') && id.slice(7);
  const a = id==='actual' ? r.actual : option ? {champion:option, ...r.pool[option].roles[0]} :
    Number.isInteger(+id) ? r.suggestions[+id] : lineupEntry(id);
  const fromBoard = a.side != null;
  const side = a.side || (r.kind==='ban'?opposite(r.side):r.side);
  show(a.champion || 'No ban',`
    ${a.champion ? `<div class="candidate"><span class="photo">${picture(a.champion)}</span>
      ${icon(a.role)}${roles[a.role]} · ${cap(side)}${!fromBoard&&r.kind==='ban'?' (denied)':''} ${label(a)}</div>` : ''}
    ${a.odd_role || odd(a.champion) ? '<p class="warning">Odd role. The model lacks evidence for this position.</p>':''}
    ${!fromBoard && r.options ? `${standout(a.champion)}<div class="leads">${leads(outlook(a.champion,a.role))}</div>` : !fromBoard && !a.odd_role ? `<p>${cap(r.side)} win% after this ${r.kind} <b>${approx(a.win,r.quality==='rough')}%</b></p>${certainty(a.champion)?`<p>${certainty(a.champion)}</p>`:''}`:''}
    ${a.champion ? `
      <p>Approximate win% points</p>
      <div class="stat">Rating ${point(a.rating)}</div>
      <div class="stat">Lane ${a.lane_vs?'vs '+safe(a.lane_vs):''} ${point(a.lane)}</div>
      <div class="stat">Bot–support duo ${a.duo_with?'with '+safe(a.duo_with):''} ${point(a.duo)}</div>
      <div class="stat">Themes ${point(a.themes)}</div>
      ${reasons(a)?`<div class="why">${reasons(a)}</div>`:''}` : ''}
    ${a.label?.includes('low')?'<p>Low: maybe good, with little pro data.</p>':''}
    ${a.label?.includes('rare')?'<p>Rare lately. Pros rarely picked or banned this in this role in the last 90 days.</p>':''}
    ${a.then ? `<p>Best continuation · ${safe(a.then)}</p>`:''}
    ${fromBoard ? '<button data-do="lineup" class="btn">View lineup</button>' :
      `<button class="btn primary" data-do="${id==='actual'?'advance':a.champion?'play':'pass'}" data-val="${safe(a.champion)}">
        ${id==='actual'?'Next move':(a.champion?(replay()?'Try ':cap(r.kind)+' ')+safe(a.champion):'No ban')}${icon('right',16)}</button>`}`);
}
function lineup() {
  const r = answer();
  show('Lineup',`${warning(r)}
    <p>Approximate win% points, for each flex pick in its likeliest role. Lanes, duos and themes show for both champions involved, so count each once.</p>
    ${['blue','red'].map(s=>headings(`<b class="${s}">${cap(s)} side</b>`)+
      (r.lineup.filter(l=>l[s]).map(l=>row({...l[s],role:l.role},null,false,true)).join('') ||
      '<p>No picks yet</p>')).join('')}`);
}

let searchId = 0, searchTimer;
function findGame(query='') {
  show('Find a game',`<label class="search">${icon('search')}<input type="search" id="query" aria-label="Search games"
    placeholder="Team, league, date or patch" value="${safe(query)}"></label><div id="games"></div>`,'wide');
  $('#query').oninput = () => searchGames(230);
  searchGames(0);
}
function searchGames(delay) {
  clearTimeout(searchTimer);
  const id = ++searchId, q = $('#query').value, box = $('#games');
  box.innerHTML = '<p>Finding games…</p>';
  searchTimer = setTimeout(async()=>{
    try {
      const {games} = await api('games?q='+encodeURIComponent(q.replace(/\bworlds\b/gi,'WLDs')));
      if (id!==searchId) return;
      // Group across midnight and side swaps. A new game 1 starts a series.
      const series = [], latest = new Map();
      for (const g of games.toReversed()) {
        const key = JSON.stringify([g.league,g.patch,...[g.blue,g.red].sort()]);
        let list = latest.get(key);
        if (!list || g.game<=list.at(-1).game || Date.parse(g.date)-Date.parse(list[0].date)>86400000) {
          list = [];
          latest.set(key,list);
          series.push(list);
        }
        list.push(g);
      }
      box.innerHTML = series.reverse().map(list=>{
        const g = list[0], last = list.at(-1);
        return `<section class="series"><div><strong>${safe(g.blue)} <span>vs</span> ${safe(g.red)}</strong>
          <p>${league(g)} · ${dateText(g.date)}${last.date!==g.date?' – '+dateText(last.date):''} · Patch ${safe(g.patch)}</p></div>
          <div>${list.map(x=>`<button class="btn" data-do="game" data-val="${x.row}" aria-label="Game ${x.game} on ${x.date}" aria-pressed="${x.row===pro?.row}">G${x.game}</button>`).join('')}</div>
          </section>`;
      }).join('') || '<p>No games found. Try a different team or date.</p>';
    } catch (e) {
      if (id===searchId) box.innerHTML = `<p>${safe(e.message)}</p><button class="btn" data-do="searchAgain">Retry</button>`;
    }
  },delay);
}
let pendingLocks;
function locks() {
  pendingLocks = new Set(draft.fearless);
  show('Fearless lock-outs',draft===own ? `
    <label class="search">${icon('search')}<input id="lockFilter" type="search" placeholder="Search champions" aria-label="Search lock-outs"></label>
    <div id="lockList" class="tiles"></div>
    <div class="between"><button class="btn" data-do="unlock">Clear</button><button class="btn primary" data-do="apply"></button></div>` :
    `<div class="tiles">${draft.fearless.map(n=>`<div class="champ"><span>${picture(n)}</span><div>${safe(n)}</div></div>`).join('') || 'None'}</div>`,'wide');
  if (draft===own) {
    $('#lockFilter').oninput = renderLocks;
    renderLocks();
  }
}
function renderLocks() {
  const q = normalize($('#lockFilter').value);
  $('#lockList').innerHTML = catalog.champions.filter(c=>normalize(c.name).includes(q)).map(({name})=>`
    <button data-do="lock" data-val="${safe(name)}" class="champ" aria-pressed="${pendingLocks.has(name)}" ${disabled(draft.moves.includes(name))}>
    <span>${picture(name)}${pendingLocks.has(name)?icon('lock'):''}</span><div>${safe(name)}</div></button>`).join('');
  $('[data-do="apply"]').textContent = 'Apply ('+pendingLocks.size+')';
}
const help = `
  <h3>Win% and cost</h3>
  <p>Blue win% assumes equally strong teams and optimal drafting from this position. The table shows win% for the side moving. Cost is the gap from its best evaluated option, in win% points.</p>
  <h3>Early picks</h3>
  <p>Picks in steps 7–12 are mostly a choice of style, so the page shows good options by role, in no order, and where each one leads: champions still open that it goes well with, and that it's good or bad into. A champion is only called out as clearly strong when the tool rates it highly and most pro drafts pick or ban it.</p>
  <h3>Search quality</h3>
  <p>Rough means an early shortlist of bans. The sample rank compares the pro move only with moves searched. Near-exact searches key options to the end. Exact solves the remaining picks.</p>
  <h3>Roles</h3>
  <p>The board lists every role a pick could still play. Roles marked SoloQ are played there, but not enough there or in pro games for the tool to allow them, so its numbers ignore them.</p>
  <h3>Tied picks</h3>
  <p>Two picks are tied when the better one is less than 2 in 3 likely to really be better, given how uncertain the ratings and matchups are. It doesn't cover how uncertain the themes are, or what the model leaves out. Only the last four picks are grouped this way.</p>
  <h3>Champion value</h3>
  <p>Rating, lane matchup, bot–support duo and themes are approximate win% points. Themes are how well a champion fits its other teammates and fares into enemies in other lanes, learned from SoloQ. For bans, the values show what the opponent is denied. Dashes mean unavailable.</p>
  <p><em>low: maybe</em> means little pro data, possibly good. <em>rare lately</em> means pros rarely picked or banned it in that role in the last 90 days.</p>
  <h3>Controls</h3>
  <p>← and → move through the draft. Press / to search. Hover a portrait for its estimated effect in each role it could play. Choose it to play a different move. Select an analysis row for details.</p>`;

// Blind review: two champions, one the pro's and one the tool's. The server says which only after the answer is saved.
let review;
const replies = {};  // unsaved answers, by position
const pending = () => replies[draft.review.id] ||= {choice:null, reason:null, note:''};
async function openReview(id) {
  const seq = ++loadingGame;
  try {
    const list = await api('review');
    id ??= draft?.review?.id ?? (list.positions.find(p=>!p.answered) || list.positions[0]).id;
    const p = await api('review/'+id);
    if (seq!==loadingGame) return;
    review = list;
    $('#boot').hidden = true;
    $('main').hidden = false;
    setDraft({first:p.first, moves:p.moves, fearless:p.fearless, review:p}, p.moves.length);
  } catch (e) {
    if (seq===loadingGame) show('Blind review',`<p>${safe(e.message)}</p>`);
  }
}
const reviewIndex = () => review.positions.findIndex(p=>p.id===draft.review.id);
function renderReviewTransport() {
  const t = current(), at = reviewIndex(), all = review.positions;
  const jump = (n, content, cls='') => `<button class="btn ${cls}" data-do="review" data-val="${all[n]?.id}" ${disabled(!all[n])}>${content}</button>`;
  $('#transport').innerHTML = `
    <div class="turn"><h1 class="${t.side}">${icon('swords',22)}${cap(t.side)} pick</h1><span>Position ${at+1} of ${all.length}</span></div>
    <div class="track positions">${all.map((p,n)=>`
      <button data-do="review" data-val="${p.id}" class="${p.answered?'past':''} ${n===at?'now':''}"
        ${titleAttr(`Position ${n+1}${p.answered?', answered':''}`)}><i></i></button>`).join('')}</div>
    <div class="controls">${jump(at-1,icon('back')+'Back')}${jump(at+1,'Next'+icon('next'))}</div>`;
}
const complete = r => r.choice && (r.choice==='either' || r.reason && (r.reason!=='other' || r.note.trim()));
function renderReview() {
  renderBoard();
  const p = draft.review, side = current().side, {answer:saved, key} = p, r = saved || pending();
  const option = o => {
    const tags = key ? [o.champion===key.real && 'Pro’s pick', o.champion===key.tool && 'Tool’s pick'].filter(Boolean) : [];
    return `<button class="option" data-do="choose" data-val="${safe(o.champion)}" aria-pressed="${r.choice===o.champion}" ${disabled(saved)}>
      <span class="photo">${picture(o.champion)}</span>
      <span class="player"><strong>${safe(o.champion)}</strong><small>${icon(o.role,14)}${roles[o.role]}${o.possible_roles.filter(x=>x!==o.role).map(x=>` or ${roles[x]}`).join('')}${soloqTags(o.soloq_roles)}</small>
      ${tags.map(t=>`<em>${t}</em>`).join('')}</span></button>`;
  };
  const verdict = !key ? '' : r.choice==='either' ? 'You called it too close.' : `You agreed with the ${r.choice===key.tool?'tool':'pro'}.`;
  const next = review.positions.find((q,n)=>!q.answered && n>reviewIndex()) || review.positions.find(q=>!q.answered);
  $('#review').innerHTML = `
    <div class="ask"><h2>Which pick is better for ${cap(side)} here?</h2>
      <p>One is what the pro picked, the other is what the tool wanted. Judge the draft, not the players.</p></div>
    <div class="options">${p.options.map(option).join('')}
      <button class="option either" data-do="choose" data-val="either" aria-pressed="${r.choice==='either'}" ${disabled(saved)}>Too close to call</button></div>
    ${saved ? `<div class="verdict"><h3>${verdict}</h3>
      ${r.reason?`<p>Your reason: ${safe(review.reasons[r.reason])}</p>`:''}${r.note?`<p>“${safe(r.note)}”</p>`:''}
      <p>The tool rates ${safe(key.tool)} ${key.cost.toFixed(1)} win% points above ${safe(key.real)}, and thinks it’s ${Math.min(99,Math.round(100*key.tool_beats_real))}% likely to be the better pick.</p>
      <p>${league(key)} · ${dateText(key.date)} · ${safe(key.blue)} vs ${safe(key.red)} · Game ${key.game}</p>
      <div class="controls">${next?`<button class="btn primary" data-do="review" data-val="${next.id}">Next position${icon('next')}</button>`:'<b>All positions answered</b>'}
        <button class="btn" data-do="inspect" data-val="${key.row}">See the tool’s analysis</button></div></div>` : `
    <div class="reasons" ${r.choice && r.choice!=='either'?'':'hidden'}><h3>Why?</h3><div role="group" aria-label="Reason">${Object.entries(review.reasons).map(([code,text])=>
      `<button class="btn" data-do="reason" data-val="${code}" aria-pressed="${r.reason===code}">${safe(cap(text))}</button>`).join('')}</div></div>
    <textarea id="note" rows="2" aria-label="Note" placeholder="${r.reason==='other' && r.choice!=='either'?'What’s the reason?':'Note (optional)'}">${safe(r.note)}</textarea>
    <div class="controls"><button class="btn primary" data-do="answer" ${disabled(!complete(r))}>Save and reveal</button><p>Answers are final.</p></div>`}
    ${p.fearless.length?`<div class="locked"><h3>${icon('lock',15)}Locked out by Fearless <span>${p.fearless.length}</span></h3>
      <div>${p.fearless.map(n=>`<span class="photo" title="${safe(n)}">${picture(n)}</span>`).join('')}</div></div>`:''}`;
  if (!saved) $('#note').oninput = e => {
    r.note = e.target.value;
    $('[data-do="answer"]').disabled = !complete(r);
  };
}
async function saveReview() {
  const {id} = draft.review, r = pending();
  $('[data-do="answer"]').disabled = true;
  try {
    await api('review/'+id, JSON.stringify({...r, reason:r.choice==='either'?null:r.reason}));
    delete replies[id];
    if (draft.review?.id===id) await openReview(id);
  } catch (e) {
    show('Could not save',`<p>${safe(e.message)}</p>`);
    if (draft.review) renderReview();
  }
}

let loadingGame = 0;
async function loadGame(row, i=0) {
  const seq = ++loadingGame;
  if (modal.open) show('Opening game','<p>Loading draft…</p>');
  try {
    const g = await api('game/'+row);
    if (seq!==loadingGame) return;
    pro = g;
    branch = null;
    modal.close();
    $('#boot').hidden = true;
    $('main').hidden = false;
    setDraft(pro,i);
    filterGrid();
  } catch (e) {
    if (seq===loadingGame) show('Could not open game',`<p>${safe(e.message)}</p><button class="btn" data-do="find">Find a game</button>`);
  }
}
function undo() {
  if (!step()) return;
  if (draft===branch && step()===branch.origin+1) return setDraft(pro,branch.origin);
  draft.moves = draft.moves.slice(0,step()-1);
  go(draft.moves.length);
}
const actions = {
  pro:()=>{loadingGame++;pro?setDraft(pro):findGame();}, review:id=>openReview(id && +id),
  choose:c=>{pending().choice=c;renderReview();}, reason:c=>{pending().reason=c;renderReview();}, answer:saveReview,
  inspect:row=>loadGame(+row,draft.moves.length), own:()=>{
    loadingGame++;
    $('#boot').hidden=true;
    $('main').hidden=false;
    setDraft(own);
    filterGrid();
  },
  first:s=>{own.first=s;go(0);}, reset:()=>{
    if (!own.moves.length) return;
    show('Reset draft?', '<p>This clears all moves and keeps your Fearless lock-outs.</p><button class="btn primary" data-do="confirm">Reset draft</button>');
  },
  confirm:()=>{modal.close();own.moves=[];go(0);},
  find:()=>findGame(), game:id=>loadGame(+id), searchAgain:()=>searchGames(0),
  go:i=>go(+i), return:()=>setDraft(pro,branch.origin), undo,
  skip:()=>($('#pool-action button') || $('#analysis button')).focus(),
  role:r=>{role=r;filterGrid();}, group:()=>{grouped=!grouped;filterGrid();},
  clear:()=>{role=''; $('#filter').value=$('#classes').value='';filterGrid();},
  play:n=>{modal.close();play(n);}, pass:()=>{modal.close();play(null);},
  advance:()=>{modal.close();go(step()+1);},
  blind:()=>{blind=!blind;go(step());}, reveal:()=>{revealed=true;renderTransport();renderResults();},
  retry:()=>{failures.delete(requestKey(step()));go(step());},
  lineup, detail, help:()=>show('Reading the analysis',help),
  close:()=>{loadingGame++;modal.close();}, locks,
  lock:n=>{if (pendingLocks.has(n)) pendingLocks.delete(n); else pendingLocks.add(n);renderLocks();},
  unlock:()=>{pendingLocks.clear();renderLocks();},
  apply:()=>{modal.close();own.fearless=[...pendingLocks].sort();go(step());}
};
modal.oncancel = ()=>loadingGame++;
document.addEventListener('click', e=>{
  const b = e.target.closest('button[data-do]');
  if (!b || b.disabled || !catalog) return;
  const {do:action,val} = b.dataset;
  actions[action](val);
  if (e.detail===0 && !b.isConnected && [document.body,modal].includes(document.activeElement)) {
    const scope = modal.open ? modal : document;
    const next = Array.from(scope.querySelectorAll('button:enabled'))
      .find(el=>el.dataset.do===action && el.dataset.val===val);
    const fallback = modal.open ? $('[data-do="close"]') :
      action==='go' ? $('.track .now') || $('.controls button:enabled') : $('#filter');
    (next || fallback)?.focus({preventScroll:true});
  }
});
document.addEventListener('keydown', e=>{
  if (modal.open || !draft || e.altKey || e.ctrlKey || e.metaKey) return;
  if (e.target.matches('textarea')) return;
  if (draft.review) {
    const to = review.positions[reviewIndex()+({ArrowRight:1,ArrowLeft:-1}[e.key] || NaN)];
    if (to) openReview(to.id);
    return;
  }
  if (e.target.matches('input,select')) {
    if (e.key==='Escape' && !e.target.value) e.target.blur();
    if (e.key==='Enter' && e.target===$('#filter')) $('#grid button:enabled')?.focus();
    return;
  }
  if (e.key==='/') {e.preventDefault();$('#filter').focus();$('#filter').select();}
  if (e.key==='ArrowRight') go(step()+1);
  if (e.key==='ArrowLeft') go(step()-1);
});
async function boot() {
  try {
    catalog = await api('champions');
    champions = new Map(catalog.champions.map(c=>[c.name,c]));
    const classes = [...new Set(catalog.champions.flatMap(c=>c.classes))].sort();
    for (const cls of classes) $('#classes').add(new Option(cls,cls));
    const {games} = await api('games');  // latest first
    await loadGame(games[0].row);
  } catch (e) {
    $('#boot').innerHTML = `Could not load champions. ${safe(e.message)} <button class="btn">Retry</button>`;
    $('#boot button').onclick = boot;
  }
}
boot();

