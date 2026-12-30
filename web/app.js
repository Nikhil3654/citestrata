let lastAnswer = null;

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  })[char]);
}
let searchStartedAt = null;
let loadingTimer = null;

// PDF search and scientific verification have different response contracts.
function normalizeSearchResponse(data, question) {
  if (!data || typeof data.answer !== "string" || !Array.isArray(data.citations)) {
    throw new Error("The PDF search API returned an unexpected response.");
  }
  const evidence = Array.isArray(data.evidence_used) ? data.evidence_used : data.evidence;
  if (!Array.isArray(evidence)) {
    throw new Error("The PDF search API did not return an evidence array.");
  }
  return { ...data, question: data.question ?? data.query ?? question, evidence };
}

async function readApiResponse(response) {
  const type = response.headers.get("content-type") || "";
  if (!type.includes("application/json")) {
    throw new Error(`API returned HTTP ${response.status} instead of JSON.`);
  }
  const data = await response.json();
  if (!response.ok) {
    const detail = typeof data.detail === "string" ? data.detail : "Request failed";
    throw new Error(`${detail} (HTTP ${response.status})`);
  }
  return data;
}

const sampleQuestions = [
  "What is self-attention and why is it useful?",
  "What is masked language modeling in BERT?",
  "What is next sentence prediction in BERT?",
  "How does retrieval augmented generation use external knowledge?",
  "What is the role of the retriever in RAG?",
  "How does LoRA reduce the number of trainable parameters?",
  "What parameters are trained in LoRA?",
  "Why does chain-of-thought prompting improve reasoning?",
];

const statusEl = document.getElementById("status");
const statusDot = document.getElementById("statusDot");
const paperListEl = document.getElementById("paperList");
const questionEl = document.getElementById("question");
const answerCard = document.getElementById("answerCard");
const loadingCard = document.getElementById("loadingCard");
const answerText = document.getElementById("answerText");
const strengthBadge = document.getElementById("strengthBadge");
const citationsEl = document.getElementById("citations");
const evidenceEl = document.getElementById("evidence");
const searchButton = document.getElementById("searchButton");
const charCounter = document.getElementById("charCounter");
const copyStatus = document.getElementById("copyStatus");
const recentQuestionsEl = document.getElementById("recentQuestions");

function recentQuestions() {
  try {
    const items = JSON.parse(localStorage.getItem("paperlensRecentQuestions") || "[]");
    return Array.isArray(items) ? items.filter(q=>typeof q==="string").slice(0,6) : [];
  } catch { return []; }
}

function saveRecentQuestion(question) {
  const next = [question, ...recentQuestions().filter((item) => item !== question)].slice(0, 6);
  localStorage.setItem("paperlensRecentQuestions", JSON.stringify(next));
  renderRecentQuestions();
}

function renderRecentQuestions() {
  const questions = recentQuestions();
  recentQuestionsEl.innerHTML = "";

  if (!questions.length) {
    recentQuestionsEl.innerHTML = `<p class="side-note">Your recent questions will appear here.</p>`;
    return;
  }

  questions.forEach((question) => {
    const button = document.createElement("button");
    button.className = "recent-question";
    button.textContent = question;
    button.addEventListener("click", () => {
      questionEl.value = question;
      updateCharCounter();
      questionEl.focus();
    });
    recentQuestionsEl.appendChild(button);
  });
}

async function loadStatus() {
  let data;
  try {
    data = await readApiResponse(await fetch("/api/health"));
  } catch (error) {
    statusEl.textContent = "API unavailable — check the server terminal";
    statusDot.classList.remove("ready");
    return;
  }

  if (data.ready) {
    statusEl.textContent = `${data.paper_count} papers · ${data.chunk_count} chunks`;
    statusDot.classList.add("ready");
  } else {
    statusEl.textContent = "Index not ready";
    statusDot.classList.remove("ready");
  }
}

async function loadPapers() {
  let data;
  try {
    data = await readApiResponse(await fetch("/api/papers"));
    if (!Array.isArray(data.papers)) throw new Error("Invalid paper list");
  } catch (error) {
    paperListEl.textContent = "Could not load papers. Check the API and refresh.";
    return;
  }

  const prior = new Map([...paperListEl.querySelectorAll("input")].map(i=>[i.value,i.checked]));
  paperListEl.innerHTML = "";

  data.papers.forEach((paper) => {
    const label = document.createElement("label");
    label.className = "paper-item";
    label.innerHTML = `<input type="checkbox" checked value="${escapeHtml(paper)}" /> <span>${escapeHtml(paper)}</span>`;
    label.querySelector("input").checked = prior.get(paper) ?? true;
    paperListEl.appendChild(label);
  });
}

function selectedPapers() {
  return Array.from(paperListEl.querySelectorAll("input:checked")).map((input) => input.value);
}

function setAllPapers(checked) {
  paperListEl.querySelectorAll("input").forEach((input) => {
    input.checked = checked;
  });
}

function searchMode() {
  return document.querySelector("input[name='searchMode']:checked").value;
}

let searchRevision = 0;
function invalidateResult() {
  searchRevision += 1;
  lastAnswer = null;
  answerCard.classList.add("hidden");
  document.getElementById("copyButton").disabled = true;
  document.getElementById("downloadButton").disabled = true;
}

function updateCharCounter() {
  invalidateResult();
  charCounter.textContent = `${questionEl.value.length} / 500`;
}

function setLoading(isLoading) {
  searchButton.disabled = isLoading;
  document.getElementById("clearButton").disabled = isLoading;
  searchButton.textContent = isLoading ? "Finding evidence..." : "Find evidence";

  if (isLoading) {
    loadingCard.classList.remove("hidden");
    answerCard.classList.add("hidden");
    searchStartedAt = Date.now();
    const update = () => {
      const seconds = Math.floor((Date.now() - searchStartedAt) / 1000);
      statusEl.textContent = `Searching and ranking evidence… ${seconds}s`;
    };
    update();
    loadingTimer = setInterval(update, 1000);
    statusDot.classList.remove("ready");
  } else {
    clearInterval(loadingTimer);
    loadingTimer = null;
    loadingCard.classList.add("hidden");
  }
}

function showError(message) {
  lastAnswer = null;
  document.getElementById("copyButton").disabled = true;
  document.getElementById("downloadButton").disabled = true;
  answerCard.classList.remove("hidden");
  document.getElementById("resultQuestion").textContent = "Search failed";
  answerText.textContent = message;
  strengthBadge.className = "badge weak";
  strengthBadge.textContent = "Request error";
  citationsEl.innerHTML = "";
  evidenceEl.innerHTML = "";
}

async function search() {
  if (searchButton.disabled) return;
  const question = questionEl.value.trim();
  const papers = selectedPapers();

  if (!question) {
    questionEl.focus();
    showError("Ask a question to begin.");
    return;
  }

  if (papers.length === 0) {
    showError("Select at least one paper to search.");
    return;
  }

  invalidateResult();
  const revision = searchRevision;
  const activeMode = searchMode();
  setLoading(true);

  try {
    const response = await fetch("/api/search", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        question,
        paper_titles: papers,
        search_mode: activeMode,
      }),
    });

    const data = normalizeSearchResponse(await readApiResponse(response), question);
    if (revision !== searchRevision) return;
    data.search_mode = activeMode;
    renderAnswer(data);
    lastAnswer = data;
    document.getElementById("copyButton").disabled = false;
    document.getElementById("downloadButton").disabled = false;
    // A storage failure must not turn a successful search into an API error.
    try { saveRecentQuestion(question); } catch (error) { console.warn(error); }
  } catch (error) {
    if (revision !== searchRevision) return;
    showError(error instanceof TypeError
      ? "Could not communicate with the API. Check the server terminal and connection."
      : (error.message || "Search failed. Please try again."));
  } finally {
    setLoading(false);
    await loadStatus();
  }
}

function badgeClass(strength) {
  if (strength === "weak") return "badge weak";
  if (strength === "moderate") return "badge moderate";
  return "badge";
}

function renderAnswer(data) {
  answerCard.classList.remove("hidden");
  document.getElementById("resultQuestion").textContent = data.question;
  answerText.textContent = data.answer;

  strengthBadge.className = badgeClass(data.evidence_strength);
  strengthBadge.textContent = `Retrieval match: ${data.evidence_strength || "unrated"}`;

  citationsEl.innerHTML = "";
  if (!data.citations.length) {
    citationsEl.innerHTML = `<div class="citation-card">No citations found for this question.</div>`;
  }

  data.citations.forEach((citation) => {
    const card = document.createElement("div");
    card.className = "citation-card";
    card.innerHTML = `
      <strong>${escapeHtml(citation.paper_title)}</strong>
      <span class="page-pill">Page ${escapeHtml(citation.page_number)}</span>
    `;
    const target = data.evidence.findIndex(c=>citation.chunk_id ? c.chunk_id===citation.chunk_id :
      c.paper_title===citation.paper_title && c.page_number===citation.page_number);
    if(target>=0){
      const link=document.createElement("a");
      link.className=card.className;link.href="#evidence-"+target;
      link.innerHTML=card.innerHTML+" ↘";
      citationsEl.appendChild(link);
    } else citationsEl.appendChild(card);
  });

  evidenceEl.innerHTML = "";
  if (!data.evidence.length) {
    evidenceEl.textContent = "No evidence passages returned.";
  }
  data.evidence.forEach((chunk, index) => {
    const scores = [];
    scores.push(`Search ${Number(chunk.search_score || 0).toFixed(3)}`);

    if (chunk.keyword_score !== null && chunk.keyword_score !== undefined) {
      scores.push(`Keyword ${Number(chunk.keyword_score).toFixed(3)}`);
    }

    if (chunk.rrf_score !== null && chunk.rrf_score !== undefined) {
      scores.push(`RRF ${Number(chunk.rrf_score).toFixed(4)}`);
    }

    if (chunk.rerank_score !== null && chunk.rerank_score !== undefined) {
      scores.push(`Rerank ${Number(chunk.rerank_score).toFixed(3)}`);
    }

    const card = document.createElement("div");
    card.className = "evidence-card";
    card.id="evidence-"+index; card.tabIndex=-1;
    card.innerHTML = `
      <strong>${index + 1}. ${escapeHtml(chunk.paper_title)}, page ${escapeHtml(chunk.page_number)}</strong>
      <p>${escapeHtml(chunk.text)}</p>
      <div class="score-row">
        ${scores.map((score) => `<span class="score-chip">${score}</span>`).join("")}
      </div>
    `;
    evidenceEl.appendChild(card);
  });
}

function answerReport() {
  if (!lastAnswer) return "";

  return [
    `Question: ${lastAnswer.question}`,
    `Search mode: ${lastAnswer.search_mode || searchMode()}`,
    "",
    "Extracted passages:",
    lastAnswer.answer,
    "",
    `Retrieval match: ${lastAnswer.evidence_strength || "unrated"}`,
    "",
    "Citations:",
    ...lastAnswer.citations.map((citation) => `- ${citation.citation}`),
    "",
    "Evidence:",
    ...lastAnswer.evidence.map((chunk, index) => (
      `${index + 1}. ${chunk.paper_title}, page ${chunk.page_number}\n${chunk.text}`
    )),
  ].join("\n");
}

searchButton.addEventListener("click", search);
document.getElementById("paperList").addEventListener("change", invalidateResult);
document.querySelectorAll('input[name="searchMode"]').forEach(el =>
  el.addEventListener("change", invalidateResult)
);

questionEl.addEventListener("input", updateCharCounter);

questionEl.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    search();
  }
});

document.getElementById("clearButton").addEventListener("click", () => {
  questionEl.value = "";
  answerCard.classList.add("hidden"); lastAnswer=null;
  updateCharCounter();
  questionEl.focus();
});

document.getElementById("randomButton").addEventListener("click", () => {
  const options=[...document.querySelectorAll(".suggestion b")].map(b=>b.textContent);
  const question=options[Math.floor(Math.random()*options.length)] || sampleQuestions[0];
  questionEl.value = question;
  updateCharCounter();
  questionEl.focus();
});

document.getElementById("selectAllPapers").addEventListener("click", () => {
  invalidateResult();
  setAllPapers(true);
});

document.getElementById("clearPapers").addEventListener("click", () => {
  invalidateResult();
  setAllPapers(false);
});

document.querySelectorAll("[data-question]").forEach((button) => {
  button.addEventListener("click", () => {
    questionEl.value = button.dataset.question;
    updateCharCounter();
    questionEl.focus();
  });
});

document.getElementById("copyButton").addEventListener("click", async () => {
  const text = answerReport();

  if (!text) return;

  try {
    await navigator.clipboard.writeText(text);
    copyStatus.textContent="Report copied.";
  } catch { copyStatus.textContent="Clipboard unavailable. Download the report instead."; }
  copyStatus.classList.remove("hidden");

  setTimeout(() => {
    copyStatus.classList.add("hidden");
  }, 1800);
});

document.getElementById("downloadButton").addEventListener("click", () => {
  const text = answerReport();

  if (!text) return;

  const blob = new Blob([text], { type: "text/plain" });
  const url = URL.createObjectURL(blob);

  const link = document.createElement("a");
  link.href = url;
  link.download = "citestrata-library.txt";
  link.click();

  URL.revokeObjectURL(url);
});

updateCharCounter();
try { renderRecentQuestions(); } catch (error) { console.warn(error); }
loadStatus();
loadPapers();