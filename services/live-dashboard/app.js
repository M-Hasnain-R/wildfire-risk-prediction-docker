const $ = (id) => document.getElementById(id);
const fmt = (v, digits=1) => v === null || v === undefined ? "—" : Number(v).toFixed(digits);
const safe = (v) => v === null || v === undefined || v === "" ? "—" : String(v);
const dt = (v) => v ? new Date(v).toLocaleString() : "—";

async function getJson(path) {
  const response = await fetch(path, {cache:"no-store"});
  if (!response.ok) throw new Error(`API ${response.status}`);
  return response.json();
}
function rows(target, values, cols, empty) {
  const node = $(target);
  if (!values.length) { node.innerHTML = `<tr><td colspan="${cols}" class="empty">${empty}</td></tr>`; return; }
  node.innerHTML = values.map(row => `<tr>${row}</tr>`).join("");
}
async function refresh() {
  try {
    const [summary, weather, fires, batches] = await Promise.all([
      getJson('/api/summary'), getJson('/api/weather?limit=12'),
      getJson('/api/fires?limit=12'), getJson('/api/batches?limit=12')
    ]);
    $('fires-count').textContent = summary.fire_detections ?? 0;
    $('weather-count').textContent = summary.weather_readings ?? 0;
    $('done-count').textContent = summary.completed_batches ?? 0;
    $('pending-count').textContent = `${summary.pending_batches ?? 0} / ${summary.processing_batches ?? 0}`;
    $('failed-count').textContent = `Failed: ${summary.failed_batches ?? 0}`;
    $('updated-at').textContent = `Updated ${new Date().toLocaleTimeString()}`;
    rows('weather-body', weather.map(x => `<td>${dt(x.observed_at)}</td><td>${fmt(x.latitude,3)}</td><td>${fmt(x.longitude,3)}</td><td>${fmt(x.temperature_2m)}</td><td>${fmt(x.relative_humidity_2m,0)}%</td><td>${fmt(x.precipitation,2)}</td><td>${fmt(x.wind_speed_10m)}</td>`), 7, 'No weather readings stored yet.');
    rows('fires-body', fires.map(x => `<td>${safe(x.acquisition_date)}</td><td>${fmt(x.latitude,3)}</td><td>${fmt(x.longitude,3)}</td><td>${fmt(x.frp,2)}</td><td>${safe(x.frp_intensity)}</td>`), 5, 'No NASA FIRMS detections are currently stored.');
    rows('batches-body', batches.map(x => `<td>${safe(x.source)}</td><td><span class="status ${safe(x.status)}">${safe(x.status)}</span></td><td>${safe(x.record_count)}</td><td>${dt(x.created_at)}</td>`), 4, 'No ingestion batches found.');
  } catch (error) {
    $('connection-label').textContent = 'API unavailable';
    $('connection-dot').className = 'dot off';
    console.error(error);
  }
}
function addEvent(data) {
  const item = document.createElement('div'); item.className = 'event';
  const counts = data.counts || {};
  item.innerHTML = `<b>${safe(data.source)}</b> · batch ${safe(data.batch_id)} · ${safe(counts.input_rows)} input rows · ${safe(data.worker_id)} · ${dt(data.processed_at)}`;
  const list = $('event-list');
  if (list.querySelector('.empty')) list.innerHTML = '';
  list.prepend(item);
  while (list.children.length > 20) list.lastElementChild.remove();
}
function connect() {
  const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
  const socket = new WebSocket(`${scheme}://${location.host}/ws/live`);
  socket.onopen = () => { $('connection-label').textContent = 'Live WebSocket connected'; $('connection-dot').className = 'dot on'; };
  socket.onmessage = (event) => {
    try { const data = JSON.parse(event.data); if (data.event === 'batch_processed') { addEvent(data); refresh(); } }
    catch (error) { console.warn('Ignored malformed live event', error); }
  };
  socket.onclose = () => { $('connection-label').textContent = 'Reconnecting…'; $('connection-dot').className = 'dot off'; setTimeout(connect, 2500); };
  socket.onerror = () => socket.close();
}
refresh(); connect(); setInterval(refresh, 30000);
