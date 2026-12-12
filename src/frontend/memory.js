// Smart answers: questions about people, scenes and objects, answered from the video memory.
(() => {
  const $ = id => document.getElementById(id);
  const form = $('questionForm');
  const question = $('questionInput');
  const select = $('videoSelect');
  const toggle = $('memoryMode');
  const status = $('memoryStatus');
  const player = $('videoPlayer');
  const messages = $('messages');
  const evidence = $('evidence');
  const others = [$('objectMode'), $('historyMode')].filter(Boolean);
  if (!form || !question || !select || !toggle || !status || !player) return;

  let busy = false;
  let watching = null;
  const lastPerson = {};  // per video: who "he" or "she" refers to in the next question

  const clock = seconds => {
    const total = Math.max(0, Math.round(seconds));
    const h = Math.floor(total / 3600), m = Math.floor((total % 3600) / 60), s = total % 60;
    return h ? `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}` : `${m}:${String(s).padStart(2, '0')}`;
  };
  const seek = seconds => { player.pause(); player.currentTime = seconds; };

  // -- mode switching -------------------------------------------------------------------
  function update() {
    if (toggle.checked) {
      for (const other of others) {
        if (other.checked) { other.checked = false; other.dispatchEvent(new Event('change')); }
      }
      question.placeholder = 'e.g. What does the woman in blue do in the first 5 minutes?';
    }
    status.hidden = !toggle.checked;
  }
  toggle.addEventListener('change', update);
  for (const other of others) {
    other.addEventListener('change', () => { if (other.checked && toggle.checked) { toggle.checked = false; update(); } });
  }
  update();

  // -- memory status for the selected video ---------------------------------------------
  async function refresh() {
    const videoId = select.value;
    clearTimeout(watching);
    if (!videoId) { status.textContent = ''; return; }
    try {
      const response = await fetch(`/api/videos/${encodeURIComponent(videoId)}/memory`);
      const state = await response.json();
      if (select.value !== videoId) return;
      if (!response.ok) { status.textContent = state.detail || `HTTP ${response.status}`; return; }
      showState(videoId, state);
      if (state.status === 'queued' || state.status === 'building') watching = setTimeout(refresh, 3000);
    } catch (error) {
      status.textContent = `Memory status unavailable: ${error.message}`;
    }
  }

  function showState(videoId, state) {
    status.replaceChildren();
    if (state.status === 'ready') {
      status.append(`Video memory ready: ${state.people} people tracked, ${state.scenes} scene notes.`);
      if (state.summary) {
        const details = document.createElement('details');
        const summary = document.createElement('summary');
        summary.textContent = 'What is in this video?';
        const body = document.createElement('p');
        body.textContent = state.summary;
        details.append(summary, body);
        status.appendChild(details);
      }
    } else if (state.status === 'missing' || state.status === 'failed') {
      status.append(state.status === 'failed' ? `${state.error} ` : 'This video has not been indexed for people and scenes yet. ');
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = 'Index it now';
      button.addEventListener('click', async () => {
        button.disabled = true;
        await fetch(`/api/videos/${encodeURIComponent(videoId)}/memory`, { method: 'POST' });
        refresh();
      });
      status.appendChild(button);
    } else {
      const percent = state.progress ? ` ${Math.round(100 * state.progress)}%` : '';
      status.append(`Indexing people and scenes (${state.stage || state.status}${percent}): ${state.message || ''}`);
    }
  }
  select.addEventListener('change', refresh);
  new MutationObserver(refresh).observe(select, { childList: true });

  // -- asking -------------------------------------------------------------------------
  function message(text, type) {
    const element = document.createElement('div');
    element.className = `message ${type}-message`;
    element.textContent = text;
    messages.querySelector('.placeholder')?.remove();
    messages.appendChild(element);
    messages.scrollTop = messages.scrollHeight;
    return element;
  }

  async function ask(text, extra = {}) {
    const videoId = select.value;
    if (!videoId) { message('Select a video first.', 'ai'); return; }
    if (busy) return;
    busy = true;
    const button = form.querySelector('button[type="submit"]');
    if (button) button.disabled = true;
    if (!extra.person_id) message(text, 'user');
    const reply = message('Starting…', 'ai');
    try {
      const started = await fetch(`/api/videos/${encodeURIComponent(videoId)}/ask`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: text, last_person_id: lastPerson[videoId] ?? null, ...extra }),
      });
      const job = await started.json();
      if (!started.ok) throw new Error(typeof job.detail === 'string' ? job.detail : `HTTP ${started.status}`);
      const result = await poll(job.job_id, reply);
      render(job.job_id, videoId, text, result, reply);
    } catch (error) {
      reply.textContent = `Error: ${error.message}`;
    } finally {
      busy = false;
      if (button) button.disabled = false;
    }
  }

  async function poll(jobId, reply) {
    for (;;) {
      await new Promise(resolve => setTimeout(resolve, 1500));
      const response = await fetch(`/api/ask/jobs/${jobId}`);
      const job = await response.json();
      if (!response.ok) throw new Error(job.detail || `HTTP ${response.status}`);
      if (job.status === 'failed') throw new Error(job.error || 'failed');
      if (job.status === 'done') return job.result;
      const percent = job.progress ? ` (${Math.round(100 * job.progress)}%)` : '';
      reply.textContent = `${job.message || job.status}${percent}`;
    }
  }

  function render(jobId, videoId, text, result, reply) {
    const file = name => `/api/ask/jobs/${jobId}/files/${encodeURIComponent(name)}`;
    reply.textContent = result.answer || 'No answer.';
    if (result.person) lastPerson[videoId] = result.person.id;
    const meta = document.createElement('div');
    meta.className = 'history-note';
    const range = result.window_text ? ` · ${clock(result.window[0])}–${clock(result.window[1])}` : '';
    meta.textContent = `Answered from: ${result.route}${result.phrase ? ` (“${result.phrase}”)` : ''}${range}`;
    reply.appendChild(meta);

    if (result.person) {
      const who = document.createElement('div');
      who.className = 'candidate-buttons';
      const image = document.createElement('img');
      image.className = 'person-photo';
      image.src = file(result.person.crop);
      image.alt = result.person.label || 'person';
      who.append(image, result.same_person ? 'Same person as before' : 'This answer is about this person');
      reply.prepend(who);
    }
    if (result.route === 'person' && result.candidates?.length) {
      const hint = document.createElement('div');
      hint.className = 'candidate-hint';
      hint.textContent = result.person
        ? 'Wrong person? Click the right one and I will tell their story instead. Otherwise ignore these.'
        : result.status === 'which_person' ? 'Click the person you mean:' : 'Closest matches. Click one to see their story:';
      reply.appendChild(hint);
      const choices = document.createElement('div');
      choices.className = 'candidate-buttons';
      for (const candidate of result.candidates.filter(c => c.id !== result.person?.id).slice(0, result.person ? 6 : 12)) {
        const choice = document.createElement('button');
        choice.type = 'button';
        choice.className = 'person-choice';
        choice.title = `${candidate.label || 'person'} (${clock(candidate.first_seen)}–${clock(candidate.last_seen)})`;
        const image = document.createElement('img');
        image.src = file(candidate.crop);
        image.alt = candidate.label || 'person';
        choice.append(image, `${clock(candidate.first_seen)}–${clock(candidate.last_seen)}`);
        choice.addEventListener('click', () => ask(text, { person_id: candidate.id }));
        choices.appendChild(choice);
      }
      reply.appendChild(choices);
    }
    if (select.value !== videoId || !evidence) return;
    evidence.replaceChildren();
    if (result.person) {
      evidence.appendChild(row(null, `Following: ${result.person.label || result.phrase}`,
        [{ image: result.person.crop, caption: 'best view' }], file));
    }
    if (result.route === 'object') {
      for (const event of result.events || []) {
        evidence.appendChild(row(event.start, event.text, (event.evidence || []).map(item => ({ ...item, caption: `${clock(item.t)} ${item.caption}` })), file));
      }
      return;
    }
    for (const fact of result.facts || []) {
      const match = fact.match(/^(?:At )?(\d+):(\d{2})/);
      const seconds = match ? Number(match[1]) * 60 + Number(match[2]) : null;
      evidence.appendChild(row(seconds, fact, [], file));
    }
    const pictures = (result.evidence || []).map(item => ({ ...item, caption: `${item.time} ${item.caption || ''}` }));
    if (pictures.length) evidence.appendChild(row(null, 'Moments', pictures, file));
  }

  function row(seconds, label, pictures, file) {
    const element = document.createElement('div');
    element.className = 'timeline-event';
    if (seconds !== null && seconds !== undefined) {
      const time = document.createElement('button');
      time.type = 'button';
      time.className = 'time';
      time.textContent = clock(seconds);
      time.addEventListener('click', () => seek(seconds));
      element.appendChild(time);
    }
    element.append(label);
    if (pictures.length) {
      const thumbs = document.createElement('div');
      thumbs.className = 'timeline-thumbs';
      for (const item of pictures) {
        const figure = document.createElement('figure');
        const image = document.createElement('img');
        image.src = file(item.image);
        image.alt = item.caption || '';
        image.loading = 'lazy';
        const caption = document.createElement('figcaption');
        caption.textContent = item.caption || '';
        figure.append(image, caption);
        if (item.t !== undefined) figure.addEventListener('click', () => seek(item.t));
        thumbs.appendChild(figure);
      }
      element.appendChild(thumbs);
    }
    return element;
  }

  form.addEventListener('submit', event => {
    if (!toggle.checked) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    const text = question.value.trim();
    if (text) ask(text);
  }, true);
})();
