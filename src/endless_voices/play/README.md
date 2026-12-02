# Interactive play

`endless-voices play` serves a game conversation sandbox on loopback. The package owns
live sessions, the HTTP interface, the local model worker and browser assets. Saved
benchmark responses are optional comparison material.

`server.py` loads prepared scenes through `view_samples`, discovers models and serves
`index.html`, `style.css` and `app.js`. `session.py` retains native conversations and
scene-specific retrieval sessions. `worker.py` isolates the active local MLX model.
Shared `inference.py` owns request accounting and local cache configuration; play does not
import benchmark runners. Browser assets use standard browser APIs without a build step.

Each `/continue` request returns newline-delimited JSON. Generation, status, text delta,
tool start and tool result events arrive before the terminal `done` or `error` event.
Tool events describe executed calls and returned evidence. OpenAI and Anthropic streams
preserve native reasoning blocks for subsequent requests, but only public text and activity
status reach the browser. Local output is parsed before display to keep native tool and
reasoning markup out of dialogue.

Hosted streaming follows the [OpenAI event protocol](https://developers.openai.com/api/docs/guides/streaming-responses)
and [Anthropic event protocol](https://platform.claude.com/docs/en/build-with-claude/streaming).
Interrupted provider streams are failed requests, with their spending reservations retained.
Failed turns do not replace the server's last completed conversation. Requests are serialized
so local worker access and spending reservations cannot overlap within this server.

The browser keeps one conversation and draft per scene and model until reload. Exported
logs contain scene prompts, visible turns, usage and retrieval events; server logs also
retain native provider bodies. The original authored target is comparison-only.

Mission conditions and eligible evidence stay fixed at the selected encounter. Free-form
player actions influence generated narration, but do not execute the gameplay interpreter
or unlock later mission encounters. The opening choices come from dataset provenance;
models do not generate new authoritative game choices.
