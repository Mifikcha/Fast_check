# ARIS with a real ChatGPT Classic supervisor

The supervisor stays in the existing Windows ChatGPT Classic conversation.
Codex CLI performs experiments. A local controller carries tasks, code, results
and explicit Wiki excerpts between them. The supervisor does not acquire a
direct local filesystem or MCP tool. First-party App tools carry text; Computer
Use creates ordinary chats and attaches original review files. No API reviewer,
cookies, browser extension, cloud relay or additional Python/npm dependency is used.

## Use

Keep Windows unlocked and the Classic conversation available. Run:

```powershell
python aris_desktop/research_loop.py doctor
python aris_desktop/research_loop.py acceptance
```

New research remains disabled in `local.json` until the real infrastructure acceptance run reaches a human-summary completion. The acceptance command requests a small synthetic task from the supervisor; the controller does not author that computation. Research run IDs beginning `ARIS-VOLHYBRID` are never auto-resumed by the watcher. Continue the volatility study only after a separate owner instruction.

The supervisor is pinned by both project and conversation IDs in `local.json`. Text uses the first-party Codex App `send_message_to_thread` and `read_thread` operations through the Python-owned relay; Python issues and authorizes each SEND/READ command, validates the exact returned user message, request ID, completed assistant turn, conversation, and Project, and refuses uncertain resend. For a review with files, the active Codex mediator uses the supported Chrome Browser Use file chooser to attach the originals and send the exact review message in one browser turn; the relay then reads the response without issuing a second SEND. Each picker batch contains at most 10 files; additional batches append to the same composer. Wait for every batch to finish and verify the exact cumulative filenames before sending one message. A hash, picker opening, or local ZIP is not delivery proof. Existing composer drafts are preserved and block the upload until resolved.

`read_thread` limits each message item to 20,000 characters. An explicit `truncated` flag, a response at that exact cap, or a missing final `ARIS_RESPONSE_END <request-id>` line keeps the response pending. The mediator reads the full visible DOM for the same completed turn, user message, and assistant message; the controller accepts it only with matching thread/project URL, IDs, SHA-256, and the final-line marker. It never resends the already-submitted request to recover a long reply.

Run the isolated, synthetic, no-attachment text acceptance with:

```powershell
python aris_desktop/research_loop.py text-acceptance
```

The controller prints `ARIS_APP_COMMAND` records containing a Python-issued
command and receipt path. The Codex mediator must consume that exact operation
with `relay_smoke_test.py authorize` before calling the named first-party App
tool, then atomically write its receipt. A stale READ can be reissued under a
new operation ID; an uncertain SEND is never repeated. This test command uses
the existing **ARIS — Acceptance Test B** conversation temporarily and does not
change the saved production Conversation ID. It sets `text_transport_ready`
only after task, one-use execution permit, result review with STOP, and the
verbatim human summary all complete. It never sets `infrastructure_ready`.

After acceptance, configure and watch as usual:

```powershell
python aris_desktop/research_loop.py configure
python aris_desktop/research_loop.py watch
```

In **«типа научный руководитель»**, enter a goal starting with `ARIS:` and specify
the iteration/time budget. ChatGPT supplies a structured plan; the watcher starts
Codex, collects actual artifacts, asks the same ChatGPT for criticism, records
the response and updates the canonical ARIS Wiki. Ordinary chat does not start
experiments. To repeat exactly the same goal, give it a new experiment name.

Example:

```text
ARIS: Проверь на синтетических данных, как отбор лучшего из 100 нулевых сигналов
меняет ложную значимость и что даёт независимая контрольная выборка.
Бюджет: 3 итерации, 20 минут. Только локальные вычисления, без установки пакетов.
```

Or start/resume from the command line without copying messages:

```powershell
python aris_desktop/research_loop.py start --goal "Research question" --rounds 3 --minutes 20
python aris_desktop/research_loop.py status RUN_ID
python aris_desktop/research_loop.py resume RUN_ID
python aris_desktop/research_loop.py stop RUN_ID
```

`STOP` in the supervisor conversation or the `stop` command stops new work and
interrupts an active executor. A stopped run never restarts automatically. To
stop the watcher itself, create `aris_desktop/STOP`; remove that file only when
you intentionally want to enable it again.

Optional per-user startup registration (no admin rights):

```powershell
python aris_desktop/research_loop.py install-startup
```

This adds `ARISDesktopResearchController` under `HKCU\Software\Microsoft\Windows\CurrentVersion\Run`.
Remove that one value to disable startup. The watcher waits for Classic to open;
it never signs in or changes app permissions. It accepts only the existing low
risk Computer Use grant for this exact Classic app, already authorized by the
owner. Any other permission/input request fails closed.

## Files and recovery

- `local.json`: private machine paths/conversation IDs; ignored by Git.
- `.aris/runs/*.json`: canonical ARIS state plus controller dispatch metadata.
- `runs/RUN_ID/`: raw requests/replies, executor JSONL, scripts, results and SVG.
- The approved vault Wiki contains ideas/experiments, typed edges and query pack.
- The vault research index and daily journal receive real iteration results.

One Windows file lock prevents two controllers from writing to the same UI.
Each message has a persistent request ID. Resume reads an already dispatched
message instead of sending it again. Unknown delivery and uncertain executor
completion pause for inspection; they do not silently repeat a paid/model call.
An executor report already on disk is reused after restart. Deadlines survive
restart and are not extended by `resume`.

The controller reloads the Desktop MCP configuration on reconnect. After a
Desktop update, run `doctor`. Keep the expected conversation open if its sidebar
link is not currently exposed by accessibility. Avoid using the Classic composer
while a run sends a message; a foreign draft is preserved and causes a pause.

Before substantive review, the executor must produce non-empty `experiment.py`,
`config.json`, `results.json`, `report.md`, `executor-report.json`, primary CSV,
`validation.json`, and a PNG/SVG/PDF plot. The controller rejects missing files,
empty code, malformed validation entries and unknown statuses. It writes
`manifest.json` with byte sizes and SHA-256 for the originals. The orchestrator
attaches the originals directly through Computer Use; it never retypes source,
CSV, or long arrays into a message. If raw data exceed upload limits, retain the
original locally, attach a deterministic excerpt and disclose its scope.

After upload, use a first-party App message to require a content-derived receipt
from the supervisor (such as source structure, row/column counts and selected
primary values) before asking for scientific criticism. Attachment names and
local checksums alone do not prove receipt. Preserve every failed invariant and
do not describe a materially failed run as successful. Same-family GPT-to-GPT
reviews remain provisional, not cross-family acceptance.

Do not treat the first-party history attachment list as the authoritative total:
in the 12-file stress run it enumerated 10 names while the supervisor read and
reported all 12. Bind the browser send receipt to the exact chips in the sent
message, then check a content-derived receipt against the full expected set.

## ARIS 2.1 evidence workflow

`aris_science.py` provides standard-library-only helpers for new runs:

- `create_review_bundle(...)` builds `review_bundle/` with `README.md`,
  `preregistration.json`, `experiment.py`, `primary_results.csv`, `results.json`,
  `validation.json`, `provenance.json`, `compute_accounting.json`, `workflow.json`,
  `manifest.json`, and `diagnostics.png` when a PNG plot exists. Missing
  preregistration/provenance is marked explicitly instead of invented.
- `register_bundle(...)` writes the run-local `artifact_registry.json`, verifies
  each bundle file by size and SHA-256, and stores a relative path so moving the
  run directory preserves recovery. `resolve_registered_bundle(...)` rechecks
  the manifest and files when reopening it.
- `checkpoint_stage(...)` atomically records complete/skipped/failed work with
  output hashes. `has_durable_workflow_checkpoint(...)` allows executor resume
  only when at least one completed scientific stage still has matching outputs.
- `validate_time_series(...)` checks an explicitly declared observation key,
  timestamp units, expected row count, required values, types, and caller-defined
  causal availability ordering. Numeric epoch values require `s`, `ms`, `us`, or
  `ns`; ISO timestamps require an explicit UTC offset and normalize to integer
  nanoseconds. The executor must supply the study-specific contract.

The persisted scientific states are `ASSIGNED`, `PREPARING`, `COMPUTING`,
`COMPUTED`, `VALIDATING`, `PACKAGING`, `AWAITING_REVIEW`, `REVIEWED`, `FAILED`,
and `STOPPED`. Scientific sub-stages are recorded separately; packaging, file
delivery, and review are completed by the controller. A verified stage output is
reused on resume, and compute remains cumulative under the existing task cap.
Unmeasured CPU/GPU and per-stage durations remain `null`.

Review level is stored per iteration: `R0_TEXT_ONLY`, `R1_ARTIFACTS_RECEIVED`,
`R2_NUMERICALLY_REPRODUCED`, `R3_EXPERIMENT_REPRODUCED`, or
`R4_INDEPENDENT_CONFIRMATION`. The controller can reach R1 only after the actual
attachment receipt and content-derived receipt pass. It never advances later
levels from a model statement; numerical reproduction requires a separately
saved, hash-verified tool output. Same-family review stays labelled separately.

Local readiness remains capability-specific. Current config has
`text_transport_ready=true` and `file_transport_ready=true`. A 56-byte probe
and a 12-file (490-byte) two-batch stress set were uploaded to the pinned
supervisor conversation; the supervisor returned the hidden per-file challenge
and byte count for all 12 files. The run-local receipts bind the target,
request/operation/message IDs, attachment names, sizes, hashes, and content
receipt. The long-response path has a real historical 20,000/24,524-character
truncation case plus regression tests at 20,000 and 25,000 characters. A fresh
live >20,000-character response was not received during the latest probe, so
that specific live scenario remains unconfirmed. `infrastructure_ready=false`
remains because the full synthetic acceptance workflow was not run and the
configured Codex CLI is unavailable; this flag does not disable the verified
file-transfer path. These checks do not establish independent scientific
reproduction.

The bundled experimental conversation bridge in `vendor/` is inactive: the
installed Desktop rejected its internal protocol. See `VENDOR.json` for the
exact source revision; the working path uses Chrome Browser Use and the
supported filechooser API, not direct app internals.

## Checks

```powershell
python -m pytest aris_desktop/test_loop.py -q -p no:cacheprovider
```

Live acceptance results and remaining limits are recorded in the vault research
report, not inferred from mocks.
