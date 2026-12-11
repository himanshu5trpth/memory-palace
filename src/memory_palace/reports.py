"""Formatters for Memory Palace: Terminal, JSON, JSON-LD, Markdown, and HTML Dossier."""

from __future__ import annotations

import html
import json
from typing import Any


def _ansi(code: str, text: str, no_color: bool) -> str:
    if no_color:
        return text
    return f"\033[{code}m{text}\033[0m"


def format_text(payload: dict[str, Any], no_color: bool = False) -> str:
    lines: list[str] = []
    if "scenario" in payload:
        lines.append(_ansi("1;35", f"Memory Palace // {payload['scenario']}", no_color))
        lines.append(_ansi("36", "Librarian note: only the right alcoves were opened.", no_color))
        lines.append(f"  Secret patterns redacted on ingest : {payload['redacted_secret_count']}")
        lines.append(
            f"  Cross-room leakage blocked         : {payload['cross_room_blocked']} ({payload['cross_room_error']})"
        )
        sup = payload["court_supersession"]
        lines.append(f"  Memory Court supersession          : {sup['old_id']} -> {sup['new_id']} ({sup['reason']})")
        feb = payload["as_of_feb"]
        lines.append(
            f"  Time Travel (as-of 2026-02-10)     : {len(feb['results'])} memories, {feb['tokens_used']}/{feb['token_budget']} tokens"
        )
        for r in feb["results"]:
            lines.append(f"    - [{r['id']}] {r['title']} (score={r['score']}, tok={r['token_count']})")
        now = payload["recall_sprint3"]
        lines.append(
            f"  Sprint 3 Recall (2026-03-10)       : {len(now['results'])} memories, {now['tokens_used']}/{now['token_budget']} tokens"
        )
        for r in now["results"]:
            lines.append(f"    - [{r['id']}] {r['title']} (score={r['score']}, tok={r['token_count']})")
        rcpt = payload["forget_receipt"]
        lines.append(
            f"  Forget Me Not receipt              : {rcpt['receipt_id']} erased={rcpt['erased_ids']} sha256={rcpt['coverage_digest'][:16]}..."
        )
        lines.append(f"  Integrity check                    : ok={payload['integrity']['ok']}")
        return "\n".join(lines)

    if "results" in payload and "token_budget" in payload:
        lines.append(
            _ansi(
                "1;36",
                f"Recall '{payload['query']}' | rooms={','.join(payload['rooms'])} | tokens={payload['tokens_used']}/{payload['token_budget']}",
                no_color,
            )
        )
        if not payload["results"]:
            lines.append("  (No valid memories fit the room, time window, and token diet.)")
        for r in payload["results"]:
            lines.append(
                f"  [{r['id']}] ({r['memory_kind']} @ {r['room']}) {r['title']} | score={r['score']} | tok={r['token_count']}"
            )
            lines.append(f"      {r['content']}")
        return "\n".join(lines)

    return json.dumps(payload, indent=2, sort_keys=True, default=str)


def format_markdown(payload: dict[str, Any]) -> str:
    if "scenario" in payload:
        rcpt = payload["forget_receipt"]
        feb = payload["as_of_feb"]
        now = payload["recall_sprint3"]
        sup = payload["court_supersession"]
        rows = [
            f"# {payload['scenario']}",
            "",
            "- **Secrets redacted on ingest**: " + str(payload["redacted_secret_count"]),
            f"- **Cross-room isolation**: `{payload['cross_room_blocked']}`",
            f"- **Memory Court**: `{sup['old_id']}` -> `{sup['new_id']}` ({sup['reason']})",
            f"- **Forget Me Not receipt**: `{rcpt['receipt_id']}` (`{rcpt['coverage_digest'][:16]}...`) erased `{', '.join(rcpt['erased_ids'])}`",
            "",
            f"## Time Travel (`as-of` 2026-02-10, {feb['tokens_used']}/{feb['token_budget']} tokens)",
        ]
        for r in feb["results"]:
            rows.append(f"- **{r['title']}** (`{r['id']}`, score `{r['score']}`): {r['content']}")
        rows.append("")
        rows.append(f"## Sprint 3 Recall (2026-03-10, {now['tokens_used']}/{now['token_budget']} tokens)")
        for r in now["results"]:
            rows.append(f"- **{r['title']}** (`{r['id']}`, score `{r['score']}`): {r['content']}")
        return "\n".join(rows)
    return "```json\n" + json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n```"


def format_html_dossier(payload: dict[str, Any]) -> str:
    """Render dark-mode interactive HTML Bitemporal Memory Alcove Dossier."""
    snapshot = payload.get("snapshot", payload)
    memories = snapshot.get("memories", payload.get("results", []))
    supersessions = snapshot.get("supersessions", [])
    receipts = snapshot.get("receipts", [payload["forget_receipt"]] if "forget_receipt" in payload else [])
    recall_now = payload.get("recall_sprint3", payload if "token_budget" in payload else None)
    as_of_feb = payload.get("as_of_feb")

    tokens_used = recall_now["tokens_used"] if recall_now else sum(m.get("token_count", 0) for m in memories)
    token_budget = recall_now["token_budget"] if recall_now else max(tokens_used, 400)
    pct = min(100, int((tokens_used / max(1, token_budget)) * 100))

    cards_html: list[str] = []
    for m in memories:
        kind = html.escape(str(m.get("memory_kind", "episodic")))
        room = html.escape(str(m.get("room", "default")))
        status = "superseded" if m.get("superseded_by") else "active"
        badge = f"<span class='pill pill-{status}'>{status}</span>"
        cards_html.append(
            f"""
            <article class="alcove-card" data-kind="{kind}" data-room="{room}" data-status="{status}">
              <div class="card-head">
                <span class="pill pill-kind">{kind}</span>
                <span class="pill pill-room">{room}</span>
                {badge}
                <span class="tok">{int(m.get('token_count', 0))} tok</span>
              </div>
              <h3>{html.escape(str(m.get('title', '')))}</h3>
              <p>{html.escape(str(m.get('content', '')))}</p>
              <div class="meta">
                <span>id: <code>{html.escape(str(m.get('id', '')))}</code></span>
                <span>valid: <code>{html.escape(str(m.get('valid_from', '')))}</code> &rarr; <code>{html.escape(str(m.get('valid_until') or 'open'))}</code></span>
              </div>
            </article>
            """
        )

    sup_rows = "".join(
        f"<li><code>{html.escape(s['old_id'])}</code> &rarr; <code>{html.escape(s['new_id'])}</code>: {html.escape(s['reason'])}</li>"
        for s in supersessions
    ) or "<li>No supersessions recorded.</li>"

    rcpt_rows = "".join(
        f"<li><code>{html.escape(r['receipt_id'])}</code> erased <code>{html.escape(', '.join(r['erased_ids']))}</code> | sha256: <code>{html.escape(r['coverage_digest'][:24])}...</code></li>"
        for r in receipts
    ) or "<li>No cascade erasures recorded.</li>"

    feb_banner = ""
    if as_of_feb:
        feb_titles = ", ".join(html.escape(r["title"]) for r in as_of_feb["results"])
        feb_banner = f"<div class='callout'><strong>Time Travel (as-of 2026-02-10):</strong> {feb_titles}</div>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Bitemporal Memory Alcove Dossier</title>
  <style>
    :root {{
      --bg: #0f1016;
      --panel: #171924;
      --border: #2a2e42;
      --text: #eef0f7;
      --muted: #9aa3ba;
      --plum: #a875ff;
      --teal: #3dd6c6;
      --ivory: #f5ebd6;
      --amber: #f5b942;
      --rose: #f26d85;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: radial-gradient(circle at top right, #1d1830, var(--bg) 55%);
      color: var(--text); padding: 28px; line-height: 1.5;
    }}
    .wrap {{ max-width: 1080px; margin: 0 auto; }}
    header {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 22px;
    }}
    h1 {{ margin: 0; font-size: 1.65rem; color: var(--ivory); }}
    .tagline {{ color: var(--teal); font-size: 0.95rem; margin-top: 4px; }}
    .meter-box {{
      background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
      padding: 12px 16px; min-width: 260px;
    }}
    .meter-bar {{
      height: 8px; background: #262a3d; border-radius: 999px; overflow: hidden; margin-top: 8px;
    }}
    .meter-fill {{ height: 100%; width: {pct}%; background: linear-gradient(90deg, var(--teal), var(--plum)); }}
    .filters {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 18px; }}
    button.tab {{
      background: var(--panel); color: var(--text); border: 1px solid var(--border);
      border-radius: 999px; padding: 6px 14px; cursor: pointer; font-size: 0.85rem;
    }}
    button.tab.active {{ background: var(--plum); color: #0f1016; border-color: var(--plum); font-weight: 600; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 14px; }}
    .alcove-card {{
      background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 16px;
    }}
    .alcove-card[data-status="superseded"] {{ opacity: 0.68; border-style: dashed; }}
    .card-head {{ display: flex; gap: 6px; align-items: center; flex-wrap: wrap; margin-bottom: 8px; }}
    .pill {{ font-size: 0.72rem; padding: 2px 8px; border-radius: 999px; font-weight: 600; }}
    .pill-kind {{ background: rgba(168,117,255,0.18); color: var(--plum); }}
    .pill-room {{ background: rgba(61,214,198,0.16); color: var(--teal); }}
    .pill-active {{ background: rgba(61,214,198,0.2); color: var(--teal); }}
    .pill-superseded {{ background: rgba(242,109,133,0.2); color: var(--rose); }}
    .tok {{ margin-left: auto; font-size: 0.78rem; color: var(--amber); }}
    h3 {{ margin: 4px 0 6px; font-size: 1.02rem; color: var(--ivory); }}
    p {{ margin: 0 0 10px; color: #d5daea; font-size: 0.9rem; }}
    .meta {{ display: flex; flex-direction: column; gap: 2px; font-size: 0.76rem; color: var(--muted); }}
    code {{ color: var(--teal); font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }}
    .panels {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 22px; }}
    .panel {{ background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 16px; }}
    .panel h2 {{ margin: 0 0 10px; font-size: 1rem; color: var(--ivory); }}
    .callout {{
      background: rgba(61,214,198,0.1); border: 1px solid rgba(61,214,198,0.35);
      border-radius: 12px; padding: 10px 14px; margin-bottom: 16px; font-size: 0.9rem;
    }}
    @media (max-width: 720px) {{ .panels {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Bitemporal Memory Alcove Dossier</h1>
        <div class="tagline">Memory Palace &mdash; Remember the right thing, not everything.</div>
      </div>
      <div class="meter-box">
        <div>Context Diet: <strong>{tokens_used} / {token_budget}</strong> tokens ({pct}%)</div>
        <div class="meter-bar"><div class="meter-fill"></div></div>
      </div>
    </header>
    {feb_banner}
    <div class="filters">
      <button class="tab active" onclick="filterCards('all', this)">All Alcoves ({len(memories)})</button>
      <button class="tab" onclick="filterCards('episodic', this)">Episodic</button>
      <button class="tab" onclick="filterCards('semantic', this)">Semantic</button>
      <button class="tab" onclick="filterCards('procedural', this)">Procedural</button>
      <button class="tab" onclick="filterCards('active', this)">Active Only</button>
    </div>
    <section class="grid" id="cards">
      {"".join(cards_html)}
    </section>
    <section class="panels">
      <div class="panel">
        <h2>Memory Court (Supersession Chain)</h2>
        <ul>{sup_rows}</ul>
      </div>
      <div class="panel">
        <h2>Forget Me Not (Cryptographic Receipts)</h2>
        <ul>{rcpt_rows}</ul>
      </div>
    </section>
  </div>
  <script>
    function filterCards(mode, btn) {{
      document.querySelectorAll('button.tab').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      document.querySelectorAll('.alcove-card').forEach(card => {{
        const show = mode === 'all' || card.dataset.kind === mode || card.dataset.status === mode;
        card.style.display = show ? 'block' : 'none';
      }});
    }}
  </script>
</body>
</html>
"""


def render_output(
    payload: dict[str, Any],
    fmt: str,
    no_color: bool = False,
    jsonld_data: dict[str, Any] | None = None,
) -> str:
    if fmt == "json":
        return json.dumps(payload, indent=2, sort_keys=True, default=str)
    if fmt == "jsonld":
        return json.dumps(jsonld_data if jsonld_data is not None else payload, indent=2, sort_keys=True, default=str)
    if fmt == "markdown":
        return format_markdown(payload)
    if fmt == "html":
        return format_html_dossier(payload)
    return format_text(payload, no_color=no_color)
