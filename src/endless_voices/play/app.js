(() => {
  'use strict';
  const get = id => document.getElementById(id);
  const data = JSON.parse(get('samples-data').textContent);
  const sessions = new Map();
  const pageSize = 40;
  let scene = data.samples[0], filtered = data.samples, page = 0, busy = false;
  const mission = sample => sample.metadata.sources[0]?.source_group.replace(/^mission \/ /, '') || sample.metadata.character_role;
  const key = () => `${scene.metadata.id}:${get('model').value}`;
  const current = () => {
    if (!scene) return null;
    if (!sessions.has(key())) sessions.set(key(), {id: null, turns: [], events: [], draft: scene.player_choices?.selected?.trim() || '', start: 'scene'});
    return sessions.get(key());
  };
  const element = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  };
  const option = (select, value, label) => {
    const node = element('option', '', label); node.value = value; select.append(node);
  };
  const showError = message => { get('error').textContent = message; get('error').hidden = !message; };
  const saved = () => data.runs[Number(get('saved-run').value)]?.responses[scene?.metadata.id];
  const completeSaved = () => saved()?.status === 'ok' && Boolean(saved()?.response);
  const scrollDialogue = () => { get('conversation').scrollTop = get('conversation').scrollHeight; };
  const nearBottom = () => get('conversation').scrollHeight - get('conversation').scrollTop - get('conversation').clientHeight < 90;
  const cost = value => value == null ? 'Cost estimate unavailable' : `$${value.toFixed(4)}`;

  option(get('identity'), 'all', 'All identities');
  [...new Set(data.samples.map(s => s.metadata.identity))].sort().forEach(id => option(get('identity'), id, id));
  option(get('split'), 'all', 'All splits');
  [...new Set(data.samples.map(s => s.metadata.split))].forEach(id => option(get('split'), id, id));
  data.live.models.forEach(model => option(get('model'), model.id, model.id));
  if (data.live.models.some(model => model.id === 'gpt-6-luna')) get('model').value = 'gpt-6-luna';
  if (!data.live.models.length) option(get('model'), '', 'No models connected');
  data.runs.forEach((run, index) => option(get('saved-run'), index, run.name));
  if (!data.runs.length) option(get('saved-run'), '', 'No saved runs loaded');
  get('saved-run').disabled = !data.runs.length;
  get('budget').textContent = data.live.budget_usd == null ? 'Hosted replies are billed to your API account.' : `Hosted spending cap: $${data.live.budget_usd}.`;
  get('provider-errors').hidden = !data.live.errors?.length;
  get('provider-error-text').textContent = (data.live.errors || []).join('\n');

  function renderLibrary() {
    get('scene-count').textContent = filtered.length;
    get('empty').hidden = Boolean(filtered.length);
    const list = get('scene-list'); list.replaceChildren();
    filtered.slice(page * pageSize, (page + 1) * pageSize).forEach(sample => {
      const button = element('button', 'scene-card');
      button.setAttribute('aria-current', String(sample === scene));
      button.append(element('strong', '', mission(sample)));
      const ordinal = data.samples.indexOf(sample) + 1;
      button.append(element('small', '', `${sample.metadata.identity} · Encounter ${String(ordinal).padStart(3, '0')}`));
      if (sessions.get(`${sample.metadata.id}:${get('model').value}`)?.id) button.append(element('small', 'resume', 'Conversation in progress ↗'));
      button.onclick = () => { scene = sample; render(); };
      button.disabled = busy;
      list.append(button);
    });
    get('position').textContent = filtered.length ? `${page * pageSize + 1}–${Math.min((page + 1) * pageSize, filtered.length)} of ${filtered.length}` : '0 encounters';
    get('previous').disabled = busy || page === 0;
    get('next').disabled = busy || (page + 1) * pageSize >= filtered.length;
  }

  function turn(parent, label, content, player = false, note = '') {
    const wrapper = element('div', player ? 'turn player' : 'turn');
    const heading = element('div', 'turn-label', label);
    if (note) heading.append(element('span', '', note));
    wrapper.append(heading, element('div', 'prose', content)); parent.append(wrapper);
    return wrapper;
  }

  function renderDialogue() {
    const state = current();
    get('history').replaceChildren(); get('turns').replaceChildren();
    if (!scene) return;
    const messages = scene.messages.slice(1, -1);
    messages.forEach((message, i) => {
      if (message.content === 'Write the opening passage of a scene.') {
        turn(get('history'), 'AWAITING CONTACT', 'Begin the encounter to hear the opening.'); return;
      }
      const content = i === messages.length - 1 && scene.player_choices && state.start === 'scene'
        ? scene.player_choices.prefix : message.content;
      turn(get('history'), i === messages.length - 1 ? 'THE ENCOUNTER' : 'EARLIER IN THE SCENE', content, false, 'authored');
    });
    if (!state.id && state.start === 'saved' && completeSaved()) turn(get('history'), 'SAVED CONTINUATION', saved().response);
    state.turns.forEach(item => turn(get('turns'), item.role === 'user' ? 'YOU / CAPTAIN' : 'SCENE CONTINUATION', item.content, item.role === 'user', item.role === 'assistant' ? item.model : ''));
    get('reply').value = state.draft;
    get('turn-count').textContent = state.id ? `${state.turns.filter(t => t.role === 'assistant' && t.result).length} live replies` : 'Opening encounter';
    get('send').textContent = state.id || state.start === 'saved' ? 'Send reply ↗' : 'Begin encounter ↗';
    get('reply-hint').textContent = state.id || state.start === 'saved' || scene.player_choices ? '⌘ / Ctrl + Enter to send. Write dialogue or an action.' : 'Leave blank to hear the opening. ⌘ / Ctrl + Enter to send.';
    get('choices').replaceChildren();
    if (!state.id && state.start === 'scene') (scene.player_choices?.options || []).forEach((text, index) => {
      const button = element('button', 'choice'); button.type = 'button';
      button.append(element('span', 'choice-number', String(index + 1).padStart(2, '0')), document.createTextNode(text.trim()));
      button.setAttribute('aria-pressed', String(state.draft.trim() === text.trim()));
      button.onclick = () => {
        state.draft = text.trim(); get('reply').value = state.draft;
        get('choices').querySelectorAll('button').forEach(node => node.setAttribute('aria-pressed', String(node === button)));
        get('reply').focus();
      };
      get('choices').append(button);
    });
    scrollDialogue();
  }

  const toolTitles = {get_mission: 'Exploring the mission map', get_history: 'Reading the mission log', search_context: 'Searching the archives', read_context: 'Opening scene records', lookup_glossary: 'Looking up game descriptions'};
  function activity(event) {
    const parent = get('activity');
    if (event.type === 'generation') {
      if (event.turn === 0) parent.append(element('div', 'activity-divider', 'NEW TRANSMISSION'));
      get('status').textContent = event.local ? 'Local model is composing a reply…' : 'Waiting for the voice link…';
      get('activity-state').textContent = 'ACTIVE';
    } else if (event.type === 'status') {
      get('status').textContent = event.message + '…';
    } else if (event.type === 'tool_start') {
      const item = element('div', 'activity-item'); item.dataset.callId = event.id;
      item.append(element('h3', '', toolTitles[event.call.name] || event.call.name), element('p', '', 'Looking up context…'));
      const details = element('details'), summary = element('summary', '', 'Inspect lookup');
      const args = typeof event.call.arguments === 'string' ? event.call.arguments : JSON.stringify(event.call.arguments, null, 2);
      details.append(summary, element('pre', '', `${event.call.name}\n${args}`)); item.append(details); parent.append(item);
      get('status').textContent = toolTitles[event.call.name] || event.call.name;
    } else if (event.type === 'tool_result') {
      const items = [...parent.querySelectorAll('.activity-item')];
      const item = items.reverse().find(node => node.dataset.callId === event.id);
      if (item) {
        item.classList.add(event.result.error ? 'failed' : 'complete');
        const count = event.result.documents?.length || 0, omitted = event.result.omitted_documents || 0;
        item.querySelector('p').textContent = event.result.error || (event.result.overview
          ? `${event.result.overview.scenes.length} scenes listed for exploration`
          : `${count} records returned${omitted ? ` · ${omitted} omitted for input limit` : ''}`);
        item.querySelector('details').append(element('pre', '', JSON.stringify(event.result, null, 2)));
      }
    } else if (event.type === 'done') {
      get('status').textContent = `${event.tool_calls} lookups · ${cost(event.cost_usd)}`;
      get('activity-state').textContent = 'RECEIVED';
    } else if (event.type === 'error') {
      get('status').textContent = 'Transmission interrupted. Your last completed turn is intact.';
      get('activity-state').textContent = 'INTERRUPTED';
      parent.append(element('p', 'error', event.message));
    }
    parent.scrollTop = parent.scrollHeight;
  }

  function renderActivity() {
    get('activity').replaceChildren(); get('status').textContent = 'Ready when you are.'; get('activity-state').textContent = 'STANDBY';
    const events = current()?.events || [];
    if (!events.length) get('activity').append(element('p', 'muted', 'Archive searches and scene lookups appear here as they happen.'));
    events.forEach(activity);
  }

  function renderComparison() {
    if (!scene) return;
    const run = data.runs[Number(get('saved-run').value)], response = saved();
    get('target').textContent = scene.messages.at(-1).content;
    get('saved-title').textContent = run?.name || 'Saved response';
    get('saved-response').textContent = response?.response || '';
    get('saved-status').textContent = !run ? 'Start the server with --run to include benchmark responses.' : !response
      ? (run.selected_ids.includes(scene.metadata.id) ? 'Selected for this run; response missing.' : 'This encounter was not selected for this run.')
      : response.status === 'ok' ? 'Completed saved response' : `Failed · ${typeof response.error === 'string' ? response.error : JSON.stringify(response.error || 'No completed response')}`;
    get('saved-activity').hidden = !response?.retrieval;
    get('saved-trace').textContent = JSON.stringify(response?.retrieval || {}, null, 2);
    const played = current()?.turns.filter(t => t.result).at(-1);
    get('played-title').textContent = played?.model || 'Latest reply';
    get('played-status').textContent = played ? `${played.result.tool_calls} lookups · ${cost(played.result.cost_usd)}` : 'Begin a conversation to compare your latest reply.';
    get('played-response').textContent = played?.content || '';
  }

  function controls() {
    const unavailable = !scene || !data.live.models.length;
    document.querySelectorAll('.library button, .library input, .library select, #model, #restart, #reply, #choices button').forEach(node => { node.disabled = busy; });
    get('model').disabled = busy || !data.live.models.length;
    get('reply').disabled = busy || unavailable;
    get('send').disabled = busy || unavailable || (current()?.start === 'saved' && !current()?.id && !completeSaved());
    get('start').disabled = busy || unavailable || Boolean(current()?.id);
    get('saved-run').disabled = busy || !data.runs.length;
    get('download').disabled = !scene;
    get('restart').disabled = busy || !scene;
    get('compare-open').disabled = !scene;
    get('context-open').disabled = !scene;
    get('previous').disabled = busy || page === 0;
    get('next').disabled = busy || (page + 1) * pageSize >= filtered.length;
  }

  function render() {
    showError('');
    get('pending').hidden = true;
    renderLibrary(); renderDialogue(); renderActivity(); renderComparison();
    if (!scene) { controls(); return; }
    const state = current(), model = data.live.models.find(m => m.id === get('model').value);
    get('mission').textContent = mission(scene);
    get('scene-identity').textContent = `${scene.metadata.identity} · ${scene.metadata.character_role}`;
    get('scene-phase').textContent = scene.messages[0].content.match(/ Scene: ([^\n]+)/)?.[1].replace(/\.$/, '').toUpperCase() || 'ENCOUNTER';
    get('scene-number').textContent = `ENCOUNTER ${String(data.samples.indexOf(scene) + 1).padStart(3, '0')} / ${scene.metadata.split.toUpperCase()}`;
    get('briefing').textContent = scene.messages[0].content;
    get('metadata').textContent = JSON.stringify(scene.metadata, null, 2);
    get('start').value = state.start;
    get('start-note').textContent = state.start === 'saved' ? (completeSaved() ? 'Continue the response selected in Compare responses.' : 'Choose a completed saved response in Compare responses.') : 'Your choices can take the scene in a new direction.';
    get('model-note').textContent = !model ? 'Connect a provider in .env or configure a downloaded local model, then restart the server.' : model.provider === 'local' ? `Local · ${model.max_input_tokens.toLocaleString()} input tokens. Replies appear after generation; archive lookups stream live.` : `${model.provider === 'anthropic' ? 'Anthropic' : 'OpenAI'} · Live dialogue and archive activity.`;
    controls();
  }

  async function readStream(response, receive) {
    if (!response.ok) { const error = await response.json(); throw Error(error.error || `Request failed (${response.status})`); }
    const reader = response.body.getReader(), decoder = new TextDecoder();
    let buffer = '', completed = false;
    const consume = line => {
      if (!line.trim()) return;
      const event = JSON.parse(line);
      if (event.type === 'error') throw Error(event.message);
      if (event.type === 'done') completed = true;
      receive(event);
    };
    try {
      while (true) {
        const {value, done} = await reader.read();
        buffer += decoder.decode(value, {stream: !done});
        let boundary;
        while ((boundary = buffer.indexOf('\n')) !== -1) { consume(buffer.slice(0, boundary)); buffer = buffer.slice(boundary + 1); }
        if (done) break;
      }
      consume(buffer);
      if (!completed) throw Error('The connection closed before the reply completed.');
    } finally { reader.releaseLock(); }
  }

  get('composer').onsubmit = async event => {
    event.preventDefault();
    if (busy || !scene || !data.live.models.length) return;
    const state = current(), text = get('reply').value.trim(), model = get('model').value;
    const startingSaved = !state.id && state.start === 'saved';
    if ((state.id || startingSaved || scene.player_choices) && !text) { showError('Choose a reply, write dialogue, or describe your next action.'); get('reply').focus(); return; }
    if (startingSaved && !completeSaved()) { showError('Choose a completed saved response first.'); return; }
    state.draft = get('reply').value; showError(''); busy = true; controls();
    const player = text ? turn(get('turns'), 'YOU / CAPTAIN', text, true) : null;
    get('pending').hidden = false; get('pending-text').textContent = ''; scrollDialogue();
    if (!state.events.length) get('activity').replaceChildren();
    let result;
    try {
      const response = await fetch('/continue', {method: 'POST', headers: {'Content-Type': 'application/json', 'X-Viewer-Token': data.live.token}, body: JSON.stringify({sample_id: scene.metadata.id, model, session_id: state.id, text, run_index: startingSaved ? Number(get('saved-run').value) : null})});
      await readStream(response, event => {
        if (event.type === 'generation') get('pending-text').textContent = '';
        if (event.type === 'text_delta') {
          get('status').textContent = 'Receiving dialogue…'; get('activity-state').textContent = 'RECEIVING';
          const follow = nearBottom(); get('pending-text').textContent += event.text; if (follow) scrollDialogue(); return;
        }
        if (event.type === 'done') { result = event; state.events.push({type: 'done', tool_calls: event.tool_calls, cost_usd: event.cost_usd}); }
        else state.events.push(event);
        activity(event);
      });
      if (startingSaved) state.turns.push({role: 'assistant', content: saved().response, model: data.runs[Number(get('saved-run').value)].name});
      if (text) state.turns.push({role: 'user', content: text});
      state.turns.push({role: 'assistant', content: result.response, model, result});
      state.id = result.session_id; state.draft = '';
      renderDialogue(); renderComparison(); renderLibrary();
    } catch (error) {
      player?.remove();
      const event = {type: 'error', message: error.message}; state.events.push(event); activity(event);
      showError(`${error.message} Your reply has been kept so you can retry.`);
    } finally {
      busy = false; get('pending').hidden = true; controls(); get('reply').focus();
    }
  };
  get('reply').oninput = () => {
    current().draft = get('reply').value;
    get('choices').querySelectorAll('button').forEach(node => node.setAttribute('aria-pressed', 'false'));
  };
  get('reply').onkeydown = event => { if ((event.metaKey || event.ctrlKey) && event.key === 'Enter') { event.preventDefault(); get('composer').requestSubmit(); } };
  get('model').onchange = render;
  get('start').onchange = () => {
    const state = current(); state.start = get('start').value;
    state.draft = state.start === 'scene' ? scene.player_choices?.selected?.trim() || '' : '';
    render();
  };
  get('restart').onclick = () => { sessions.delete(key()); render(); };
  get('saved-run').onchange = () => { renderComparison(); if (!current()?.id && current()?.start === 'saved') render(); };
  for (const name of ['compare', 'context']) {
    const dialog = get(name === 'compare' ? 'comparison' : 'context');
    get(`${name}-open`).onclick = () => { if (name === 'compare') renderComparison(); dialog.showModal(); };
    get(`${name}-close`).onclick = () => dialog.close();
  }
  function filter() {
    const query = get('search').value.trim().toLowerCase();
    filtered = data.samples.filter(sample => (get('identity').value === 'all' || sample.metadata.identity === get('identity').value) && (get('split').value === 'all' || sample.metadata.split === get('split').value) && [mission(sample), sample.metadata.id, sample.metadata.identity, sample.metadata.character_role, ...sample.metadata.topics].join(' ').toLowerCase().includes(query));
    page = 0; renderLibrary();
  }
  get('search').oninput = filter; get('identity').onchange = filter; get('split').onchange = filter;
  get('previous').onclick = () => { page--; renderLibrary(); get('scene-list').scrollTop = 0; };
  get('next').onclick = () => { page++; renderLibrary(); get('scene-list').scrollTop = 0; };
  get('download').onclick = () => {
    const state = current();
    const value = {sample_id: scene.metadata.id, mission: mission(scene), model: get('model').value, start: state.start, encounter: scene.messages.slice(0, -1), turns: state.turns, activity: state.events};
    const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], {type: 'application/json'}));
    const link = element('a'); link.href = url; link.download = `${scene.metadata.id}-conversation.json`; link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  render();
})();
