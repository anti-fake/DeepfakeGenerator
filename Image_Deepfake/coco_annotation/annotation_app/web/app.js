const byId = id => document.getElementById(id);
const ui = Object.fromEntries([
  "author", "filter", "progress", "image-list", "list-view", "list-empty", "list-prev", "list-next", "list-range",
  "target", "image", "markers", "image-error", "image-empty",
  "image-viewport", "zoom-in", "zoom-out", "zoom-reset",
  "prev", "jump", "position", "total", "next", "model", "caption", "identity",
  "reference", "reference-help", "notes", "reference-list", "status", "save", "skip",
  "translation", "translation-notice", "translation-note"
].map(id => [id, byId(id)]));

const prefix = "coco-annotation:";
function preference(key, value) {
  try {
    if (value === undefined) return localStorage.getItem(prefix + key);
    localStorage.setItem(prefix + key, value);
  } catch {
    return null;
  }
}

ui.author.value = preference("name") || "";
ui.author.addEventListener("input", () => preference("name", ui.author.value));

const normalHelp = ui["reference-help"].textContent;
const pointLimit = 512;
const pageSize = 40;
const zoomLevels = [1, 1.25, 1.5, 2, 2.5, 3, 4];
let zoomIndex = 0;
let drag = null;
const viewButtons = Array.from(ui["list-view"].querySelectorAll("button"));
let listPage = 0;
let renderedPage = -1;
let renderedSelection;
let catalog;
let annotator;
let reviewItems = [];
let selection = [];
let selected = -1;
let filter = "";
let listView = "all";
let completed = new Set();
let skipped = new Set();
let annotationState = "draft";
let translation = null;
let points = new Map();
let version = 0;
let caret = 0;
let armedAt = null;
let highlighted = null;
let busy = false;
let dirty = false;

function active() {
  return selection[selected];
}

function status(message, isError = false) {
  ui.status.textContent = message;
  ui.status.dataset.state = isError ? "error" : "";
}

async function request(path, options) {
  const response = await fetch(path, options);
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || "요청에 실패했어요.");
  return value;
}

function imageReady() {
  return ui.image.complete && ui.image.naturalWidth > 0 && ui["image-error"].hidden;
}

function controls() {
  const hasImage = Boolean(active());
  const editing = hasImage && !busy;
  const ready = editing && imageReady();
  ui["zoom-in"].disabled = !ready || zoomIndex === zoomLevels.length - 1;
  ui["zoom-out"].disabled = !ready || zoomIndex === 0;
  ui["zoom-reset"].disabled = !ready || zoomIndex === 0;
  ui["zoom-reset"].textContent = (zoomLevels[zoomIndex] * 100) + "%";
  ui["image-viewport"].dataset.pannable = String(ready && zoomIndex > 0 && armedAt === null);
  ui.filter.disabled = !catalog || busy;
  for (const button of viewButtons) {
    button.disabled = !catalog || busy;
    button.setAttribute("aria-pressed", String(button.dataset.view === listView));
  }
  ui["list-prev"].disabled = busy || listPage === 0;
  ui["list-next"].disabled = busy || (listPage + 1) * pageSize >= selection.length;
  ui["image-list"].setAttribute("aria-busy", String(busy));
  ui.notes.disabled = !editing;
  ui.prev.disabled = !editing || selected === 0;
  ui.next.disabled = !editing || selected >= selection.length - 1;
  ui.position.disabled = !editing;
  ui.reference.disabled = !ready;
  ui.reference.setAttribute("aria-pressed", String(armedAt !== null));
  ui.reference.textContent = armedAt === null ? "위치 참조 추가" : "위치 선택 취소";
  ui.target.disabled = !ready || armedAt === null;
  ui["reference-help"].textContent = armedAt === null
    ? normalHelp
    : "이미지에서 지점을 선택하세요. Esc 키로 취소할 수 있어요.";
  ui.save.disabled = !editing;
  ui.skip.disabled = !editing || annotationState === "skipped";
}

function viewCenter() {
  const viewport = ui["image-viewport"];
  const bounds = viewport.getBoundingClientRect();
  return {
    x: bounds.left + viewport.clientWidth / 2,
    y: bounds.top + viewport.clientHeight / 2
  };
}

function pointOnImage(clientX, clientY) {
  const box = ui.image.getBoundingClientRect();
  const normalize = value => Math.min(1, Math.max(0, value));
  return {
    x: normalize((clientX - box.left) / box.width),
    y: normalize((clientY - box.top) / box.height)
  };
}

function centerImagePoint(point) {
  const viewport = ui["image-viewport"];
  const center = viewCenter();
  const box = ui.image.getBoundingClientRect();
  viewport.scrollLeft += box.left + box.width * point.x - center.x;
  viewport.scrollTop += box.top + box.height * point.y - center.y;
}

function changeZoom(index) {
  if (index < 0 || index >= zoomLevels.length || index === zoomIndex) return;
  const viewport = ui["image-viewport"];
  const center = viewCenter();
  const anchor = pointOnImage(center.x, center.y);
  zoomIndex = index;
  viewport.style.setProperty("--zoom", zoomLevels[index]);
  viewport.tabIndex = index ? 0 : -1;
  if (index) centerImagePoint(anchor);
  else viewport.scrollTo(0, 0);
  controls();
}

function cancelReference() {
  armedAt = null;
  controls();
}

function rememberCaret() {
  caret = ui.notes.selectionDirection === "backward" ? ui.notes.selectionStart : ui.notes.selectionEnd;
}

function usedPoints() {
  const ids = new Set(Array.from(ui.notes.value.matchAll(/\[@([1-9][0-9]*)\]/g), match => Number(match[1])));
  return Array.from(ids, id => points.get(id)).filter(Boolean);
}

function focusImagePoint(point) {
  cancelReference();
  highlighted = point.id;
  renderPoints();
  if (zoomIndex && imageReady()) centerImagePoint(point);
}

function renderTranslation() {
  const section = ui.translation;
  const notice = ui["translation-notice"];
  const note = ui["translation-note"];
  section.hidden = !active() || listView !== "ready" || annotationState !== "completed";
  notice.hidden = true;
  note.hidden = true;
  note.replaceChildren();
  if (section.hidden) return;

  const text = translation?.note;
  const stale = translation?.stale || dirty;
  notice.textContent = "";
  if (!translation) notice.textContent = "아직 영어 번역이 없어요.";
  else if (!text) notice.textContent = "번역할 때 원문 메모가 비어 있었어요.";
  else if (stale) notice.textContent = "이전 버전의 원문을 번역한 내용이에요.";
  notice.hidden = !notice.textContent;
  if (!text) return;

  note.hidden = false;
  for (const part of text.split(/(\[@[1-9][0-9]*\])/g)) {
    const reference = part.match(/^\[@([1-9][0-9]*)\]$/);
    const point = reference && !stale ? points.get(Number(reference[1])) : null;
    if (!point) {
      note.append(part);
      continue;
    }
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = part;
    button.setAttribute("aria-label", "Show reference " + point.id);
    button.addEventListener("click", () => {
      if (busy || !imageReady()) return;
      focusImagePoint(point);
      viewport.scrollIntoView({ block: "nearest" });
    });
    note.append(button);
  }
}

function renderPoints() {
  ui.markers.replaceChildren();
  ui["reference-list"].replaceChildren();
  const visiblePoints = usedPoints();
  ui["reference-list"].hidden = visiblePoints.length === 0;
  for (const point of visiblePoints) {
    const marker = document.createElement("span");
    marker.className = "marker";
    marker.classList.toggle("selected", point.id === highlighted);
    marker.textContent = point.id;
    marker.style.left = (point.x * 100) + "%";
    marker.style.top = (point.y * 100) + "%";
    if (imageReady()) ui.markers.append(marker);

    const link = document.createElement("button");
    link.classList.toggle("selected", point.id === highlighted);
    link.type = "button";
    const token = "[@" + point.id + "]";
    link.textContent = token;
    link.setAttribute("aria-label", "참조 " + point.id + "의 위치와 텍스트 보기");
    link.addEventListener("click", () => {
      const offset = ui.notes.value.indexOf(token);
      ui.notes.focus();
      ui.notes.setSelectionRange(offset, offset + token.length);
      rememberCaret();
      focusImagePoint(point);
    });
    ui["reference-list"].append(link);
  }
}

function renderImageList(followSelection = false) {
  const list = ui["image-list"];
  if (followSelection) listPage = Math.max(0, Math.floor(selected / pageSize));
  const first = listPage * pageSize;
  const visible = selection.slice(first, first + pageSize);
  if (listPage !== renderedPage || selection !== renderedSelection) {
    const entries = visible.map((item, offset) => {
      const row = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.className = "image-list-item";
      button.addEventListener("click", () => {
        if (selected !== first + offset) move(first + offset);
      });

      const thumb = document.createElement("img");
      thumb.className = "list-thumbnail";
      thumb.alt = "";
      thumb.loading = "lazy";
      thumb.decoding = "async";
      thumb.width = thumb.height = 44;
      const imageKey = encodeURIComponent(item.id);
      thumb.addEventListener("error", () => { thumb.src = "/images/" + imageKey; }, { once: true });
      thumb.src = "/thumbnails/" + imageKey;

      const info = document.createElement("span");
      info.className = "list-info";
      const model = document.createElement("strong");
      model.textContent = catalog.models[item.model];
      const sample = document.createElement("small");
      sample.textContent = "캡션 " + item.caption_id + " · 샘플 " + item.sample_index;
      info.append(model, sample);

      const done = document.createElement("span");
      done.className = "list-reviewed";
      done.hidden = true;
      done.setAttribute("role", "img");
      button.append(thumb, info, done);
      row.append(button);
      return row;
    });
    list.replaceChildren(...entries);
    list.scrollTop = 0;
    renderedPage = listPage;
    renderedSelection = selection;
  }

  let current;
  Array.from(list.children).forEach((row, offset) => {
    const button = row.firstElementChild;
    const selectedRow = first + offset === selected;
    button.setAttribute("aria-current", String(selectedRow));
    const id = visible[offset].id;
    const passed = skipped.has(id);
    const badge = button.lastElementChild;
    badge.hidden = !passed && !completed.has(id);
    badge.classList.toggle("skipped", passed);
    badge.setAttribute("aria-label", passed ? "큰 문제 없이 넘김" : "작성 완료");
    badge.textContent = passed ? "넘김" : "✓";
    if (selectedRow) current = row;
  });
  ui["list-empty"].hidden = selection.length !== 0;
  ui["list-empty"].textContent = {
    all: "남은 검수 항목이 없어요.",
    ready: "작성 완료된 항목이 없어요.",
    skipped: "큰 문제 없이 넘긴 항목이 없어요."
  }[listView];
  ui["list-range"].textContent = visible.length
    ? (first + 1).toLocaleString("ko-KR") + "–" + (first + visible.length).toLocaleString("ko-KR")
    : "0";
  controls();
  if (followSelection && current) {
    const bounds = list.getBoundingClientRect();
    const row = current.getBoundingClientRect();
    if (row.top < bounds.top) list.scrollTop += row.top - bounds.top;
    else if (row.bottom > bounds.bottom) list.scrollTop += row.bottom - bounds.bottom;
  }
}

function itemsFor(model, view) {
  const source = view === "all" ? reviewItems : catalog.items;
  const items = model ? source.filter(item => item.model === model) : source;
  if (view === "skipped") return items.filter(item => skipped.has(item.id));
  if (view === "ready") return items.filter(item => completed.has(item.id));
  return items.filter(item => !completed.has(item.id) && !skipped.has(item.id));
}

function updateProgress() {
  const count = selection.length.toLocaleString("ko-KR");
  if (listView === "all") {
    const total = filter ? reviewItems.filter(item => item.model === filter).length : reviewItems.length;
    ui.progress.textContent = "남음 " + count + " / " + total.toLocaleString("ko-KR");
  } else {
    ui.progress.textContent = (listView === "ready" ? "완료 " : "넘김 ") + count + "장";
  }
}

function showSelection(items, index, model, view) {
  selection = items;
  selected = index;
  filter = model;
  listView = view;
  ui.filter.value = model;
  ui.position.value = index < 0 ? "" : index + 1;
  ui.position.max = String(items.length);
  ui.total.textContent = "/ " + items.length.toLocaleString("ko-KR");
  preference("image", active()?.id || "");
  preference("filter", model);
  preference("view", view);
  updateProgress();
  renderImageList(true);
}

function markDirty() {
  if (!dirty) {
    dirty = true;
    renderTranslation();
  }
  rememberCaret();
  status("저장 전");
  renderPoints();
}

for (const event of ["select", "keyup", "click", "blur"]) {
  ui.notes.addEventListener(event, rememberCaret);
}
ui.notes.addEventListener("input", markDirty);
ui.image.addEventListener("load", () => {
  controls();
  renderPoints();
});
ui.image.addEventListener("error", () => {
  ui["image-error"].hidden = false;
  cancelReference();
  renderPoints();
});

ui["zoom-in"].addEventListener("click", () => changeZoom(zoomIndex + 1));
ui["zoom-out"].addEventListener("click", () => changeZoom(zoomIndex - 1));
ui["zoom-reset"].addEventListener("click", () => changeZoom(0));

const viewport = ui["image-viewport"];
viewport.addEventListener("pointerdown", event => {
  if (viewport.dataset.pannable !== "true" || event.pointerType !== "mouse" || event.button !== 0) return;
  const bounds = viewport.getBoundingClientRect();
  if (event.clientX - bounds.left >= viewport.clientWidth || event.clientY - bounds.top >= viewport.clientHeight) return;
  event.preventDefault();
  drag = {
    pointerId: event.pointerId, x: event.clientX, y: event.clientY,
    left: viewport.scrollLeft, top: viewport.scrollTop
  };
  viewport.setPointerCapture(event.pointerId);
  viewport.dataset.dragging = "true";
});
viewport.addEventListener("pointermove", event => {
  if (drag?.pointerId !== event.pointerId) return;
  viewport.scrollLeft = drag.left + drag.x - event.clientX;
  viewport.scrollTop = drag.top + drag.y - event.clientY;
});
viewport.addEventListener("lostpointercapture", () => {
  drag = null;
  viewport.dataset.dragging = "false";
});

ui.reference.addEventListener("pointerdown", rememberCaret);
ui.reference.addEventListener("click", () => {
  if (armedAt !== null) {
    cancelReference();
    ui.notes.focus();
    return;
  }
  armedAt = caret;
  controls();
  ui.target.focus({ preventScroll: true });
  viewport.scrollIntoView({ block: "nearest" });
});

ui.target.addEventListener("click", event => {
  if (armedAt === null || !imageReady()) return;
  const used = usedPoints();
  if (used.length >= pointLimit) {
    status("이미지 한 장에는 위치 참조를 512개까지 저장할 수 있어요.", true);
    cancelReference();
    return;
  }
  const client = event.detail ? { x: event.clientX, y: event.clientY } : viewCenter();
  const { x, y } = pointOnImage(client.x, client.y);
  const id = Math.max(0, ...points.keys()) + 1;
  const token = "[@" + id + "]";
  const at = Math.min(armedAt, ui.notes.value.length);
  if (ui.notes.value.length + token.length > ui.notes.maxLength) {
    status("메모가 최대 길이에 도달했어요.", true);
    cancelReference();
    return;
  }
  points.set(id, { id, x, y });
  highlighted = id;
  cancelReference();
  ui.notes.focus();
  ui.notes.setRangeText(token, at, at, "end");
  markDirty();
});

function rememberAnnotationState(id, state) {
  completed.delete(id);
  skipped.delete(id);
  if (state === "completed") completed.add(id);
  if (state === "skipped") skipped.add(id);
}

function savedStatus() {
  if (annotationState === "completed") return "작성 완료";
  if (annotationState === "skipped") return "큰 문제 없이 넘김";
  return version ? "임시 저장" : "미작성";
}

async function save(state = annotationState) {
  const item = active();
  if (!item || busy) return false;
  const note = ui.notes.value;
  const references = usedPoints();
  const name = ui.author.value;
  busy = true;
  armedAt = null;
  controls();
  status("저장 중");
  try {
    const result = await request("/api/annotation", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image_id: item.id, annotator_id: annotator, annotator_name: name,
        note, references, version, status: state
      })
    });
    version = result.version;
    dirty = false;
    annotationState = result.status;
    if (translation) translation.stale = true;
    renderTranslation();
    rememberAnnotationState(item.id, annotationState);
    status(savedStatus());
    return true;
  } catch (error) {
    status(error.message, true);
    return false;
  } finally {
    busy = false;
    controls();
  }
}

function showImage(item, value) {
  version = value?.version || 0;
  annotationState = value?.status || "draft";
  translation = value?.translation ?? null;
  points = new Map((value?.references || []).map(point => [point.id, point]));
  highlighted = null;
  dirty = false;
  caret = 0;
  ui.notes.value = value?.note || "";
  ui.notes.setSelectionRange(0, 0);
  ui.model.hidden = !item;
  ui.model.textContent = item ? catalog.models[item.model] : "";
  ui.caption.textContent = item ? catalog.captions[item.caption_id] : "";
  ui.identity.textContent = item ? "캡션 " + item.caption_id + " · 샘플 " + item.sample_index : "";
  ui["image-error"].hidden = true;
  ui["image-empty"].hidden = Boolean(item);
  ui.target.hidden = !item;
  viewport.hidden = !item;
  const nextImage = item ? "/images/" + encodeURIComponent(item.id) : null;
  if (ui.image.getAttribute("src") !== nextImage) {
    zoomIndex = 0;
    viewport.style.removeProperty("--zoom");
    viewport.tabIndex = -1;
    viewport.scrollTo(0, 0);
  }
  if (item) {
    ui.image.src = nextImage;
    ui.image.alt = "COCO 캡션 " + item.caption_id + " · " + catalog.models[item.model];
  } else {
    ui.image.removeAttribute("src");
    ui.image.alt = "";
  }
  renderPoints();
  renderTranslation();
  status(item ? savedStatus() : "");
}

async function move(position, model = filter, preferredId = "", view = listView) {
  if (!catalog || busy) return;
  if (dirty && !(await save())) {
    ui.filter.value = filter;
    ui.position.value = selected + 1;
    return;
  }
  let items = itemsFor(model, view);
  if (model === filter && view === listView && items.length === selection.length
      && items.every((item, index) => item === selection[index])) {
    items = selection;
  }
  const preferred = items.findIndex(item => item.id === preferredId);
  let next = preferred >= 0 ? preferred : Math.max(0, Math.min(position, items.length - 1));
  let item = items[next];
  let value = null;
  busy = true;
  armedAt = null;
  controls();
  status("불러오는 중");
  try {
    while (item) {
      const query = new URLSearchParams({ annotator, image: item.id });
      value = await request("/api/annotation?" + query);
      rememberAnnotationState(item.id, value.status);
      const matchingView = value.status === "completed" ? "ready" : value.status === "skipped" ? "skipped" : "all";
      if (view === matchingView) break;
      items = itemsFor(model, view);
      if (next >= items.length) next = 0;
      item = items[next];
      value = null;
    }
    showSelection(items, item ? next : -1, model, view);
    showImage(item, value);
  } catch (error) {
    ui.filter.value = filter;
    if (active()) ui.position.value = selected + 1;
    status(error.message, true);
  } finally {
    busy = false;
    controls();
  }
}

async function finish(state) {
  const item = active();
  const position = selected;
  if (!item || !(await save(state))) return;
  const items = itemsFor(filter, listView);
  const current = items.findIndex(entry => entry.id === item.id);
  const next = current < 0 ? position : current + 1;
  if (current < 0) {
    showSelection(items, -1, filter, listView);
    showImage(null, null);
  }
  if (items.length) await move(next < items.length ? next : 0);
}

ui.save.addEventListener("click", () => finish("completed"));
ui.skip.addEventListener("click", () => finish("skipped"));
ui.prev.addEventListener("click", () => move(selected - 1));
ui.next.addEventListener("click", () => move(selected + 1));
ui.filter.addEventListener("change", () => move(0, ui.filter.value, active()?.id));
ui["list-view"].addEventListener("click", event => {
  const view = event.target.closest("button")?.dataset.view;
  if (view && view !== listView) move(0, filter, active()?.id, view);
});
ui["list-prev"].addEventListener("click", () => {
  listPage -= 1;
  renderImageList();
  ui["image-list"].querySelector("button")?.focus();
});
ui["list-next"].addEventListener("click", () => {
  listPage += 1;
  renderImageList();
  ui["image-list"].querySelector("button")?.focus();
});
ui.jump.addEventListener("submit", event => {
  event.preventDefault();
  if (ui.position.value) move(Number(ui.position.value) - 1);
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && armedAt !== null) {
    cancelReference();
    ui.notes.focus();
  }
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && active()) {
    event.preventDefault();
    finish("completed");
  }
});
window.addEventListener("beforeunload", event => {
  if (dirty) {
    event.preventDefault();
    event.returnValue = "";
  }
});

try {
  const previousId = preference("annotator") || "";
  const query = new URLSearchParams();
  if (/^[0-9a-f]{32}$/.test(previousId)) query.set("previous_annotator", previousId);
  catalog = await request("/api/catalog?" + query);
  if (!catalog.annotator_id || !Array.isArray(catalog.review_ids) || !Number.isInteger(catalog.review_per_pair)) {
    throw new Error("어노테이션 서버를 재시작한 뒤 새로고침해 주세요.");
  }
  annotator = catalog.annotator_id;
  preference("annotator", annotator);
  const reviewIds = new Set(catalog.review_ids);
  reviewItems = catalog.items.filter(item => reviewIds.has(item.id));
  completed = new Set(catalog.reviewed);
  skipped = new Set(catalog.skipped);
  const offered = new Set(catalog.items.map(item => item.model));
  for (const [id, name] of Object.entries(catalog.models)) {
    if (offered.has(id)) ui.filter.add(new Option(name, id));
  }
  const previous = preference("filter");
  const previousView = preference("view") === "submitted" ? "ready" : preference("view");
  const initialView = viewButtons.some(button => button.dataset.view === previousView) ? previousView : "all";
  await move(0, offered.has(previous) ? previous : "", preference("image") || "", initialView);
} catch (error) {
  status(error.message, true);
}
