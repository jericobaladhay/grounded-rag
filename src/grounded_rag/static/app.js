// Every value from the server is inserted with textContent, never innerHTML,
// so text from the model or the documents can never run as code.
const $ = (id) => document.getElementById(id);

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function pdfLink(source, page) {
  return `/files/${encodeURIComponent(source)}#page=${page}`;
}

function setStatus(message, isError = false) {
  $("status").textContent = message;
  $("status").className = isError ? "card status error" : "card status";
}

function renderAnswer(data) {
  const answer = $("answer");
  answer.replaceChildren();
  answer.className = data.refused ? "answer refused" : "answer";

  // Turn each [n] marker into a link that opens the cited PDF page
  const byNumber = new Map(data.passages.map((p) => [p.number, p]));
  for (const part of data.answer.split(/(\[\d+\])/)) {
    const match = part.match(/^\[(\d+)\]$/);
    const passage = match && byNumber.get(Number(match[1]));
    if (passage) {
      const link = el("a", match[1], "cite");
      link.href = pdfLink(passage.source, passage.page);
      link.target = "_blank";
      link.rel = "noopener";
      link.title = `${passage.source}, page ${passage.page}`;
      answer.append(link);
    } else {
      answer.append(document.createTextNode(part));
    }
  }

  const meta = $("meta");
  meta.replaceChildren();
  if (data.citations.length) {
    meta.append(el("span", "Sources:"));
    for (const c of data.citations) {
      const link = el("a", `[${c.number}] ${c.source}, p. ${c.page}`);
      link.href = pdfLink(c.source, c.page);
      link.target = "_blank";
      link.rel = "noopener";
      meta.append(link);
    }
  }
  meta.append(el("span", `${(data.latency_ms / 1000).toFixed(1)}s`));

  const passages = $("passages");
  passages.replaceChildren();
  for (const p of data.passages) {
    const block = el("div", undefined, "passage");
    block.append(
      el("div", `[${p.number}] ${p.source}, page ${p.page}  ·  similarity ${p.score.toFixed(2)}`, "passage-head"),
      el("div", p.text, "passage-text"),
    );
    passages.append(block);
  }
}

async function ask(question) {
  $("ask-button").disabled = true;
  $("result").classList.add("hidden");
  setStatus("Searching the documents and writing an answer. On a laptop CPU this takes 30 to 40 seconds.");
  try {
    const resp = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      const detail = typeof data.detail === "string" ? data.detail : "Please enter a question of 3 to 500 characters.";
      throw new Error(detail);
    }
    renderAnswer(data);
    $("status").classList.add("hidden");
    $("result").classList.remove("hidden");
  } catch (err) {
    setStatus(err.message || "Something went wrong.", true);
  } finally {
    $("ask-button").disabled = false;
  }
}

$("ask-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (question) ask(question);
});

for (const button of $("examples").querySelectorAll("button")) {
  button.addEventListener("click", () => {
    $("question").value = button.textContent;
    ask(button.textContent);
  });
}
