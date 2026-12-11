// Object history mode: follow one object through a long video (who left it, who took it).
(() => {
  const $ = id => document.getElementById(id);
  const form = $('questionForm');
  const question = $('questionInput');
  const select = $('videoSelect');
  const toggle = $('historyMode');
  const controls = $('historyControls');
  const phrase = $('historyPhrase');
  const pick = $('historyPick');
  const clear = $('historyClear');
  const note = $('historySelection');
  const describe = $('historyDescribe');
  const objectMode = $('objectMode');
  const player = $('videoPlayer');
  const overlay = $('selectOverlay');
  const messages = $('messages');
  const evidence = $('evidence');
  if (!form || !question || !select || !toggle || !controls || !player || !overlay) return;

  let selection = null;   // {t, x1, y1, x2, y2} in 0-1 video coordinates
  let drag = null;
  let busy = false;

  function clock(seconds) {
    const total = Math.max(0, seconds);
    const hours = Math.floor(total / 3600);
    const minutes = Math.floor((total % 3600) / 60);
    const secs = (total % 60).toFixed(1).padStart(4, '0');
    return hours ? `${hours}:${String(minutes).padStart(2, '0')}:${secs}` : `${minutes}:${secs}`;
  }

  function span(start, end) {
    return Math.abs(end - start) < 0.6 ? clock(start) : `${clock(start)}–${clock(end)}`;
  }

  function seek(seconds) {
    player.pause();
    player.currentTime = seconds;
  }

  // -- mode switching ---------------------------------------------------------------
  function update() {
    controls.hidden = !toggle.checked;
    if (toggle.checked && objectMode && objectMode.checked) {
      objectMode.checked = false;
      objectMode.dispatchEvent(new Event('change'));
    }
    if (toggle.checked) question.placeholder = 'e.g. Who took the laptop that was left on the table?';
  }
  toggle.addEventListener('change', update);
  objectMode?.addEventListener('change', () => {
    if (objectMode.checked && toggle.checked) {
      toggle.checked = false;
      update();
    }
  });
  update();

  // -- selecting the object on the paused video ---------------------------------------
  function contentRect() {
    const box = player.getBoundingClientRect();
    if (!player.videoWidth || !player.videoHeight) return null;
    const scale = Math.min(box.width / player.videoWidth, box.height / player.videoHeight);
    const width = player.videoWidth * scale;
    const height = player.videoHeight * scale;
    return { left: box.left + (box.width - width) / 2, top: box.top + (box.height - height) / 2, width, height };
  }

  function normalised(event) {
    const rect = contentRect();
    if (!rect) return null;
    const clamp = v => Math.min(1, Math.max(0, v));
    return { x: clamp((event.clientX - rect.left) / rect.width), y: clamp((event.clientY - rect.top) / rect.height) };
  }

  function drawBox(box) {
    const ratio = window.devicePixelRatio || 1;
    overlay.width = overlay.clientWidth * ratio;
    overlay.height = overlay.clientHeight * ratio;
    const context = overlay.getContext('2d');
    context.clearRect(0, 0, overlay.width, overlay.height);
    const rect = contentRect();
    if (!box || !rect) return;
    const stage = overlay.getBoundingClientRect();
    const x = (rect.left - stage.left + box.x1 * rect.width) * ratio;
    const y = (rect.top - stage.top + box.y1 * rect.height) * ratio;
    const w = (box.x2 - box.x1) * rect.width * ratio;
    const h = (box.y2 - box.y1) * rect.height * ratio;
    context.lineWidth = 2 * ratio;
    context.strokeStyle = '#ff28c8';
    context.fillStyle = 'rgba(255, 40, 200, 0.15)';
    context.fillRect(x, y, w, h);
    context.strokeRect(x, y, w, h);
  }

  pick?.addEventListener('click', () => {
    if (!player.videoWidth) {
      note.textContent = 'Load a video first.';
      return;
    }
    player.pause();
    overlay.hidden = false;
    drawBox(null);
    note.textContent = 'Drag a box around the object on the video.';
  });

  clear?.addEventListener('click', () => {
    selection = null;
    clear.hidden = true;
    overlay.hidden = true;
    note.textContent = '';
  });

  overlay.addEventListener('pointerdown', event => {
    const point = normalised(event);
    if (!point) return;
    drag = { start: point, end: point };
    overlay.setPointerCapture(event.pointerId);
  });

  overlay.addEventListener('pointermove', event => {
    if (!drag) return;
    drag.end = normalised(event) || drag.end;
    drawBox(ordered(drag.start, drag.end));
  });

  overlay.addEventListener('pointerup', () => {
    if (!drag) return;
    const box = ordered(drag.start, drag.end);
    drag = null;
    if (box.x2 - box.x1 < 0.005 || box.y2 - box.y1 < 0.005) {
      note.textContent = 'The box is too small; drag around the object.';
      drawBox(null);
      return;
    }
    selection = { t: player.currentTime, ...box };
    drawBox(box);
    clear.hidden = false;
    note.textContent = `Selected at ${clock(selection.t)}. Questions now follow this object.`;
  });

  function ordered(a, b) {
    return { x1: Math.min(a.x, b.x), y1: Math.min(a.y, b.y), x2: Math.max(a.x, b.x), y2: Math.max(a.y, b.y) };
  }

  player.addEventListener('play', () => { overlay.hidden = true; });
  select.addEventListener('change', () => clear?.click());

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

  async function ask(extra = {}) {
    const videoId = select.value;
    const objectPhrase = (phrase.value || '').trim();
    if (!videoId) { message('Select a video first.', 'ai'); return; }
    if (!objectPhrase) { message('Enter the object to follow, e.g. "laptop".', 'ai'); return; }
    if (busy) return;
    busy = true;
    const button = form.querySelector('button[type="submit"]');
    if (button) button.disabled = true;
    const body = { object_phrase: objectPhrase, question: question.value.trim(), describe_people: !!describe?.checked };
    if (selection && extra.instance === undefined) body.selection = selection;
    Object.assign(body, extra);
    message(body.question || `What happened to the ${objectPhrase}?`, 'user');
    const status = message('Starting…', 'ai');
    try {
      const started = await fetch(`/api/videos/${encodeURIComponent(videoId)}/object-history`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
      });
      const job = await started.json();
      if (!started.ok) throw new Error(job.detail || `HTTP ${started.status}`);
      const result = await poll(job.job_id, status);
      render(job.job_id, videoId, result, status, objectPhrase);
    } catch (error) {
      status.textContent = `Object history error: ${error.message}`;
    } finally {
      busy = false;
      if (button) button.disabled = false;
    }
  }

  async function poll(jobId, status) {
    for (;;) {
      await new Promise(resolve => setTimeout(resolve, 1500));
      const response = await fetch(`/api/object-history/jobs/${jobId}`);
      const job = await response.json();
      if (!response.ok) throw new Error(job.detail || `HTTP ${response.status}`);
      if (job.status === 'failed') throw new Error(job.error || 'failed');
      if (job.status === 'done') return job.result;
      const percent = job.stage === 'scan' ? ` (${Math.round(100 * (job.progress || 0))}%)` : '';
      status.textContent = `${job.message || job.status}${percent}`;
    }
  }

  function render(jobId, videoId, result, status, objectPhrase) {
    status.textContent = result.answer;
    const file = name => `/api/object-history/jobs/${jobId}/files/${encodeURIComponent(name)}`;
    if (result.other_instances?.length) {
      const row = document.createElement('div');
      row.className = 'candidate-buttons';
      row.append('Follow another one: ');
      for (const other of result.other_instances.slice(0, 8)) {
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = `#${other.id} ${clock(other.first_seen)}–${clock(other.last_seen)}`;
        button.title = 'Ask the same question about this object';
        button.addEventListener('click', () => {
          phrase.value = objectPhrase;
          ask({ instance: other.id });
        });
        row.appendChild(button);
      }
      status.appendChild(row);
    }
    if (select.value !== videoId || !evidence) return;
    evidence.replaceChildren();
    const thumb = result.instance?.thumbnail;
    if (thumb) {
      evidence.appendChild(eventRow({ start: thumb.t, end: thumb.t, text: `The ${objectPhrase} followed (#${result.instance.id})`,
        evidence: [{ t: thumb.t, image: thumb.crop, caption: 'close-up' }, { t: thumb.t, image: thumb.scene, caption: 'in the scene' }] }, file));
    }
    for (const event of result.events || []) evidence.appendChild(eventRow(event, file));
  }

  function eventRow(event, file) {
    const row = document.createElement('div');
    row.className = 'timeline-event';
    const time = document.createElement('button');
    time.type = 'button';
    time.className = 'time';
    time.textContent = span(event.start, event.end);
    time.addEventListener('click', () => seek(event.start));
    row.append(time, event.text);
    if (event.evidence?.length) {
      const thumbs = document.createElement('div');
      thumbs.className = 'timeline-thumbs';
      for (const item of event.evidence) {
        const figure = document.createElement('figure');
        const image = document.createElement('img');
        image.src = file(item.image);
        image.alt = item.caption;
        image.loading = 'lazy';
        const caption = document.createElement('figcaption');
        caption.textContent = `${clock(item.t)} ${item.caption}`;
        figure.append(image, caption);
        figure.addEventListener('click', () => seek(item.t));
        thumbs.appendChild(figure);
      }
      row.appendChild(thumbs);
    }
    return row;
  }

  form.addEventListener('submit', event => {
    if (!toggle.checked) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    ask();
  }, true);
})();
