# Tiny-Eyes v2 — spec

## Decisioni del proprietario (24/11/2026) — prevalgono sul testo sotto

1. **Obiettivo:** il modello più piccolo possibile, che gira in locale ed è efficiente, capace di browser use, ottenuto con RL. Abbandonare Mirage e il vincolo "solo pixel" è accettato: AXTree testuale più screenshot on demand.
2. **WebArena-Verified resta nel mix di training.** Se lo screening dà zero segnale, aumentare il thinking budget e il contesto (la 3090 ha margine) prima di ridurne la quota.
3. **Mac 2019 come host degli ambienti:** si possono fermare gli altri carichi (container harness-rsi, llama-server dell'utente) per i benchmark e le run. Prima di fermarli: elencarli e annotare come riavviarli. Dopo: riavviarli per i test umani.
4. **Testare la visione presto:** è un gate da fare subito, non rimandarlo. Verificare che i pesi HF abbiano il vision encoder, che vLLM serva l'immagine, che il modello legga uno screenshot reale e che veRL gestisca un turno multi-step con immagine nella risposta del tool.
5. **La v1 è chiusa** con il tag `v1` (commit 347666c). Il bench sui siti reali v1→v5b è in [tag v1](https://github.com/AntonioSabbatellaUni/tiny-eyes-rl/blob/v1/results/2026-11-24_realsite_bench_v2.md).
6. **Screenshot (decisione serale 24/11/2026): initial screenshot + on demand.** Override di §0 e §4.3 per la variante mm: la policy riceve UNO screenshot automaticamente insieme alla PRIMA osservazione di ogni episodio, poi altri solo dopo `get_screenshot()`. Il budget `max_screenshots` (4 per episodio) conta anche quello iniziale. Config `screenshot_policy: initial+on_demand`; restano `on_demand` e `none` (variante AXTree). Evidenza: [image action probe](https://github.com/AntonioSabbatellaUni/tiny-eyes-rl/blob/3181e571ce304f011034f60ba21180dd3a09aa5e/results/v2/2026-11-24_image_action_probe.md) (screenshot+AXTree 12/15 contro AXTree-only 10/15). Resta vietato inviare pixel a ogni step o dopo reset/errori senza richiesta; l'immagine iniziale non entra mai nella loss mask.

---

# Tiny-Eyes v2 — Technical specification & implementation roadmap

**Data:** 24 novembre 2026 · **Stato:** proposta operativa, pronta per review e implementazione · **Destinatari:** agenti di sviluppo e coordinatore

## 0. Mandato e decisioni architetturali

Obiettivo: addestrare un web agent generalizzabile e leggero, basato su Qwen3.5-0.8B, mediante solo RL con reward verificabili. Il contributo del progetto è la policy e l'efficienza del training, non la ricostruzione del browser o la generazione di nuovi benchmark.

**Requisiti vincolanti:**
- Qwen3.5-0.8B (checkpoint post-trained originale, non il modello pretraining `-Base`) come punto di partenza proposto; mantenere il modello Mirage step40 per confronto.
- RL-only / GRPO; niente SFT, teacher, distillazione o generazione di trajectory per training supervisionato.
- Rimuovere Mirage dalla pipeline v2; conservarlo nella baseline v1.
- BrowserGym come interfaccia primaria di osservazione, azioni e task. Playwright come executor. Riutilizzare le implementazioni native, non riscriverle.
- AXTree testuale di default. **Nessuno screenshot, pixel, image embedding o visual token deve essere inviato alla policy se questa non ha richiesto esplicitamente `get_screenshot()`.** Vale anche per reset, errori, navigazione, prefill e retry.
- Screenshot on demand tramite il vision encoder nativo; conservare la possibilità di ragionare e agire in modalità testuale senza immagini.
- Environment esistenti: MiniWoB++ esteso, WebShop Small, WebArena-Verified. Nessun nuovo sito sintetico. VisualWebArena/WorkArena e benchmark web live rimangono possibili estensioni, non prerequisiti.
- Reward originali, nessun LLM judge nel training iniziale, nessuna reward shaping ad hoc.
- Mac Intel 2019 (8 core, 32 GB RAM) come candidato environment host; Vast.ai come candidato GPU host. Misurare prima di assumere che la separazione sia più efficiente.
- Task inizialmente read-only o session-isolated; no stato backend condiviso modificabile tra rollout.
- Non affittare GPU, interrompere processi esterni, distruggere istanze o eliminare checkpoint senza autorizzazione esplicita. I test locali non devono interrompere sessioni utente in corso.

**Convenzioni:** MUST = requisito; SHOULD = preferenza motivata; DEFAULT = proposta modificabile prima della prima run, non un risultato misurato. I nomi di file/API del progetto qui proposti vanno adattati al repository effettivo. Non dichiarare completata una fase senza evidenza.

## 1. Baseline, stato e principi di comparazione

Dai file DIARY.md e STATUS.log del 24/11:
- v1: 3 famiglie MiniWoB, Qwen3.5-0.8B, GRPO, fino a step40. Held-out: 125/300 base con merge percettivo vs 210/300 step40 (95 button, 59 link, 56 text). Step30 = 203/300; step40 non significativamente migliore. Step40 è un ramo da step20 con optimizer reinizializzato.
- Real-site v1: 0/6 base, 1/6 trained. Tra i problemi: azioni stale dopo navigazione, `done` scartato, verificatore URL. Il v2 di quel benchmark non è concluso nei log consegnati.
- FastEnv v2: browser persistenti e context isolati già esplorati. Mirage su x86 era molto più lento di ARM: circa 7 s/call sul Mac Intel (misura sotto contesa); sullo Xeon vast ~6 s/call. Browser-only Intel: goto+seed 127 ms, screenshot hi-res 221 ms, da rimisurare a macchina idle.
- Full FT su RTX 3090 ha incontrato OOM in log-prob/entropy e necessità di optimizer offload; precedenti limiti RAM, Ray e PID/thread. Conservare le mitigazioni e verificare nuovamente con traiettorie più lunghe.
- I checkpoint HF e i log sono dichiarati locali, gli optimizer state precedenti sono stati persi con la distruzione delle istanze. Verificarli prima di assumere disponibilità.

Non comparare direttamente v1 e v2 come se cambiassero soltanto i pesi: cambiano observation, action space e potenzialmente timing. Per stimare l'effetto RL, confrontare modello originale vs trained **nello stesso harness v2**. Per stimare il contributo dell'architettura, confrontare pipeline complete su task comuni con obiettivo e verificatore identici.

## 2. Architettura target

```text
                           VAST GPU HOST
  ┌──────────────────────────────────────────────────────────┐
  │ veRL GRPO (actor + optimizer)                            │
  │     ↕ weight sync / rollout orchestration                │
  │ vLLM multimodal, continuous batching                     │
  │     ↕ async agent loop + environment client              │
  └───────────────────────────┬──────────────────────────────┘
                              │ authenticated private tunnel
                              │ text observations / actions
                              │ image ONLY on explicit request
  ┌───────────────────────────▼──────────────────────────────┐
  │ MAC INTEL: environment gateway, leases, metrics          │
  │ browser workers → isolated Playwright browser contexts   │
  │ BrowserGym observation / native actions / validation     │
  │ MiniWoB++ | WebShop adapter | WebArena-Verified adapter   │
  │ local site backends (or separate host if justified)       │
  └──────────────────────────────────────────────────────────┘
```

Separare tre livelli: benchmark task e reward, browser runtime e observation serialization, rollout/trainer. Inizialmente usare BrowserGym stock come reference implementation. Non introdurre un fork complesso finché non emergono bottleneck misurati. Il codice attuale di BrowserGym usa API Playwright sincrone: per riuso browser fra più context usare ownership per worker/thread/processo coerente, oppure una migrazione async esplicita con test di parità. Non condividere oggetti Playwright sincroni arbitrariamente tra thread.

## 3. Fase 0 — Inventory, freeze e setup riproducibile (P0)

1. Ispezionare repository, branch, working tree, macchina M5 e Mac Intel, porte, servizi e resource quota; NON usare kill/rm indiscriminati. Identificare i processi demo v1 e altri job, segnalare quali si propone di fermare.
2. Salvare manifest di commit, modelli, checksum, versione Python, BrowserGym, Playwright/Chromium, veRL, vLLM, Torch/CUDA/Transformers. Verificare la presenza di pesi HF original/step40 con vision encoder completo (non presumere che i GGUF testuali precedenti bastino).
3. Creare branch v2 separato (es. `feat/browsergym-rl-v2`). Conservare baseline v1 eseguibile, log, risultati e recorder. Non modificare retroattivamente risultati precedenti.
4. Pin di dipendenze e lockfile; evitare upgrade contemporanei non necessari. Testare compatibilità in ambiente isolato. Documentare piattaforma host/VM/container, quota CPU, RAM e PID.
5. Definire cartelle per configurazioni, task manifests, risultati, metrics, test e artefatti. Non inserire credenziali o dati sensibili nel repository.

**Gate G0:** manifest verificato, test v1 invariati, branch v2 disponibile, modello originale caricato, nessuna interruzione di servizi esterni. Se una macchina o un peso è indisponibile, registrare il blocker e procedere con ciò che è disponibile.

## 4. Fase 1 — BrowserGym stock: observation e action contract (P0)

### 4.1 Bootstrap

Installare e pin `browsergym-core`, `browsergym-miniwob`, successivamente `browsergym-webarena-verified` e relativa dipendenza. Installare Chromium compatibile con Playwright. Usare API ufficiali Gymnasium: `reset(seed=...)`, `step(action)`, `close()`; verificare gli environment ID e i kwargs nella versione installata, senza affidarsi a identificativi inventati.

```python
# Schema indicativo, non codice verificato contro il repo locale.
obs, info = env.reset(seed=task_seed)
obs, reward, terminated, truncated, info = env.step(action)
```

### 4.2 Observation testuale

Default: utilizzare `axtree_object` con formatter nativo BrowserGym (flattening + BID), metadata essenziali: goal, URL attivo, titolo/tab, focus, stato/valori accessibili, azione precedente e relativo errore. Usare proprietà di visibilità e interattività quando disponibili. No HTML grezzo completo nella baseline; DOM snapshot resta disponibile al server per diagnostica e metadata. Non rimuovere offscreen content/heading/static text indiscriminatamente: task di question answering e scroll richiedono contesto semantico.

```text
Goal: Find the article about Alan Turing.
URL: https://example.test/wiki
Active tab: 0
[12] textbox "Search Wikipedia" value=""
[13] button "Search"
[14] heading "Welcome"
Last action: none
```

Usare i BID realmente prodotti dalla versione installata (stringhe, non assumere ID numerici). Formattazione deterministica, limiti di token espliciti, indicazione di contenuto troncato, preservare elementi interattivi e stato. Sanitizzare segreti/password e distinguere dati pagina non fidati dalle istruzioni del sistema. Non includere reward, task internals, reference answers o evaluator info nelle osservazioni.

### 4.3 Screenshot on demand — requisito critico

Esporre il solo tool custom `get_screenshot()` (nessuna mutazione pagina). Ritorna immagine reale della pagina attiva come tool response multimodale + viewport size, observation version e, se utile, breve AXTree corrente. DEFAULT raw screenshot; overlay BID/SoM come variante sperimentale separata, usando helper nativi ove disponibili. Non convertire immagini in testo base64 per il modello: usare input multimodale supportato dal processor.

- Default reset/step: osservazione senza immagine; né URL immagine né placeholder che attivi vision encoder. Config `vision_mode=on_demand`; `off` per controllo sperimentale. Non implementare always-on come default; eventuale confronto futuro richiede decisione separata.
- `get_screenshot()` è una decisione del modello, non azione automatica di recovery. Non deve fare click, step del benchmark, cambiare reward o resettare timer; conta nel budget complessivo delle decisioni.
- L'immagine rimane nella storia del rollout secondo il normale contesto del modello; non viene aggiunta una nuova copia a ogni step. Non affermare che il vision encoder non venga più usato in seguito: dipende da caching e implementazione. Registrare visual tokens e numero di immagini.
- Stock BrowserGym cattura screenshot ad ogni obs: per MVP, filtrare prima della serializzazione verso il client. Tenere distinti `screenshots_captured`, `screenshots_transferred`, `images_added_to_model_context`. Il recorder può salvare immagini per debug, ma mai passarle alla policy automaticamente. Dopo profiling, introdurre lazy capture dietro flag; catturare live solo alla richiesta, mantenendo schema Gym o usando adapter separato e testando parità. No screenshot cached se lo stato è cambiato.
- Limite iniziale: max 4 richieste/episodio, budget visual token e resize fissati dopo smoke test; scelta provvisoria, riportare quanti episodi saturano il limite. Nessuna penalità reward per richiesta durante il pilot.
- Task con goal contenente immagini escluse dal primo curriculum: fornire immagini dell'obiettivo richiederebbe una decisione esplicita sul contratto. Non silently convertire/escludere goal multimodali in eval ufficiali.

**Test obbligatori:** zero immagini nel payload iniziale e dopo normali click/fill/error; una immagine solo dopo chiamata esplicita; coerenza viewport/coordinate; due context non si scambiano immagini; nessuna modifica reward/time semantics da tool; nessuna nuova immagine inviata in caso di retry automatico non richiesto; immagine reale decodificabile da modello; audit log della richiesta e immagini.

### 4.4 Action space

Riutilizzare i gruppi nativi sicuri BrowserGym: BID, coordinate, keyboard, tab, nav e misc/chat (nomi effettivi dei subset da verificare nel pin). Azioni esemplificative:

| Gruppo | Primitive da esporre |
|---|---|
| BID | click, dblclick, fill, clear, focus, hover, press, select_option, drag_and_drop |
| Coordinate | mouse_click, mouse_dblclick, mouse_move, mouse_up/down se presenti, mouse_drag_and_drop |
| Keyboard | keyboard_press, keyboard_type, keyboard_down/up, inserimento testo se presente |
| Navigation | goto, go_back, go_forward |
| Tabs | new_tab, tab_close, tab_focus |
| Misc / chat | scroll, noop, send_msg_to_user, eventuale report_infeasible nativo |
| Custom | get_screenshot() |

Generare schema/prompt dalla definizione nativa, non duplicare firma e implementazione. Baseline: una action call per decisione (`multiaction=False` ove supportato; altrimenti parser che rifiuta più azioni senza eseguirle). Il modello può scegliere tutte le primitive abilitate; non concatenare azioni su ID stale. Aggiornare observation dopo ogni azione; action non valida → feedback e budget consumato, senza retry invisibile. Non troncate risposte a N azioni scartando `done`.

Per terminazione usare semantica nativa, inclusa `send_msg_to_user(text)` quando necessaria per task che richiedono risposta; se serve un `finish` del wrapper, esplicitarne la mappatura e validare sempre tramite task evaluator. Nessun auto-success su URL. Se l'env termina nativamente, non eseguire altre azioni.

**Sicurezza/reward integrity:** no subset Python, arbitrary JS/DOM mutation, `eval`/`exec`, file://, API di amministrazione, filesystem, shell, verifier endpoints, secrets. `goto` soltanto host benchmark consentiti, includendo redirect/network egress policy. Bloccare accesso diretto all'admin backend; non introdurre oracle selector o target BID nella policy. Un browser action non è una chiamata HTTP arbitraria al backend.

**Gate G1:** MiniWoB 3 task storici eseguibili stock, scripted success e reward coerenti con implementazione ufficiale; test di parser, stale ID, navigation, termination, error e vision request superati; recorder verifica assenza di immagini non richieste. CLI e prompt documentati.

## 5. Fase 2 — Environment expansion e reward (P0)

### 5.1 MiniWoB++ esteso

Enumerare i task registrati nel pin. Partire con 15–25 famiglie effettivamente disponibili (numero proposto), senza escludere automaticamente i task che Mirage non supportava. Candidati da verificare: click-button, click-link, enter-text, login-user, search-engine, choose-list, enter-password, enter-text-2, click-checkboxes, click-dialog, click-menu, click-tab, use-autocomplete, navigate-tree. Includere qualche task multistep, form, scrolling, disambiguazione e controllo di stato. Aggiungere task visivi solo dopo supporto screenshot e verifica goal.

Manifest per task: ID, difficulty preliminare, horizon, skill tags, seed range/split, action requirements, task backend, isolation class, reward semantics, baseline success, timeout, oracle validation. Conservare un subset storico di 300 episodi come regression; riservare intere famiglie e nuovi seed al test non usato per tuning.

### 5.2 WebShop Small

Usare repo originale e configurazione ufficiale `./setup.sh -d small`, dopo aver controllato dipendenze e assets. Eseguire il sito web reale, non il solo text env. Se non esiste integrazione BrowserGym compatibile, scrivere un adapter sottile: reset sessione, goal ufficiale, Playwright page + observation/action BrowserGym, reward originale e terminal state. Verificare che il set small contenga goal validi per il catalogo ridotto; manifest goal ID e split. Il browser/session ID deve essere unico per rollout, pur condividendo goal e stato iniziale all'interno del gruppo GRPO.

Reward WebShop: usare score nativo continuo e registrare separatamente exact success (definizione ufficiale, tipicamente full score), partial score e timeout. Mai inventare reward leggendo arbitrariamente testo della pagina; recuperare server-side risultato verificato tramite adapter. Verificare equivalenza di reward con implementazione ufficiale su casi corretti, parziali e errati. Non caricare il catalogo full finché small non è stabile; misurare RAM del server e indice.

### 5.3 WebArena-Verified

Usare package BrowserGym ufficiale e release compatibile WebArena-Verified. Preferire un solo backend a basso footprint e con task read-only verificabili, ad esempio uno dei siti shopping/Reddit/GitLab, dopo inventory effettivo di immagini, RAM e task disponibili. Non scaricare tutto preventivamente. Usare solo le immagini/container del benchmark richiesti dai task scelti (verificare eventuali dipendenze cross-site). Health check, reset ufficiale e URL mapping per deploy.

Selezionare inizialmente 20–40 task candidati read-only o con stato per sessione: ricerca info, navigazione, filtri, confronti, estrazione dati. Escludere mutazioni backend, task cross-site non deployati e dipendenze che rompono isolamento. Verificare ogni task con scripted/human reference quando disponibile; non usare le reference nella policy. Non usare l'originale WebArena con judge non deterministici nel training iniziale.

### 5.4 Reward e terminazione comuni

| Environment | Fonte reward | Stato |
|---|---|---|
| MiniWoB | `env.step()` / task.validate ufficiale | Integrazione nativa |
| WebShop | scorer ufficiale della sessione / adapter | Da implementare e validare |
| WebArena-Verified | evaluator ufficiale tramite BrowserGym | Integrazione disponibile, da verificare |

Adapter restituisce `reward_raw`, `terminated`, `truncated`, `reward_valid`, `terminal_reason` e info riservate al trainer. Training reward: valore episodico secondo semantica nativa (non sommare reward ripetuti se sono score di stato; controllare spec di ciascun task). Se terminal score richiede una risposta o un validate finale, chiamarlo esattamente secondo contratto. Preserve native score, non shaping e non penalità per numero di screenshot; se scale non [0,1], dichiarare mapping prima del training. Per timeout di policy usare reward secondo regole benchmark; distinguere dall'infra failure. Errori infrastrutturali non diventano automaticamente reward zero.

**Gate G2:** scripted/known-success e known-failure validati per ogni adapter; verificatori inaccessibili alla policy; almeno un set multistep realmente eseguibile per MiniWoB e WebShop; WebArena-Verified smoke con backend deployato e task validi. Se WebArena è bloccato, pilot MiniWoB+WebShop può procedere solo come run separata esplicitamente etichettata, non dichiarare il requisito multi-environment interamente completato.

## 6. Fase 3 — Environment server e parallelismo sul Mac Intel (P0)

### 6.1 Resource audit e reference benchmark

Registrare modello CPU, core/thread effettivi, RAM disponibile, memory pressure/swap, spazio disco, quota Docker/VM, processi e porte, temperatura/frequenza CPU, limiti PID/file descriptor. Tenere separato il costo dei backend WebShop/WebArena da quello dei browser. Prima di fermare servizi, chiedere approvazione per l'elenco preciso; utilizzare shutdown scoped e graceful. Non fermare altre applicazioni o job dell'utente.

Eseguire benchmark idle su BrowserGym stock e confrontare con FastEnv v2 storico. Misurare reset cold/warm, navigazione, azione, estrazione DOM/AXTree, screenshot, validazione reward, serializzazione, throughput e resource usage. Separare costo del modello, del browser e del backend. Valutare parametri `slow_mo`, pre-observation delay e wait policy solo con test di equivalenza: non eliminare attese necessarie per pagine dinamiche.

### 6.2 Pool architetturale

- Uno o pochi processi Chromium persistenti per worker; context Playwright nuovi o ripuliti per episodio. Un solo rollout controlla un context in un dato momento.
- Riutilizzare lifecycle e lease pool del progetto se corretti. Non creare 32 processi browser se 4 browser con più context sono sufficienti.
- BrowserGym stock rilancia Chromium durante reset: se questo è un bottleneck, introdurre adapter/patch minima e versionata per browser lifecycle; mantenere task setup/teardown, azioni, osservazioni e validation ufficiali. Testare seeded parity prima di abilitare ottimizzazioni.
- Worker owning thread/process, per-context lock, bounded queue, TTL, cancellation, lease generation e recovery dopo crash. Un context non può essere riassegnato finché il teardown è completato. Usare fresh context per ogni episodio come default.
- Nessuna affinità rigida 1 context = 1 core: oversubscription è desiderabile per workload I/O-bound, fino alla saturazione effettiva. Non promettere 4 context/core senza benchmark.

| Configurazione | Worker | Context per worker | Totale |
|---|---:|---:|---:|
| S0 | 1 | 1 | 1 |
| S1 | 2 | 4 | 8 |
| S2 | 4 | 4 | 16 |
| S3 | 4 | 8 | 32 |
| S4 | 4 | 12 | 48 |
| S5 | 4 | 16 | 64 |

Ripetere con mix di task, sia carico continuo scripted sia carico intermittente simile a rollout reali; almeno 3 ripetizioni di 3–5 minuti per livello dopo warm-up, se sostenibile. I valori sono default proposti. Salire di configurazione solo se stabile. Misurare obs/s, episodes/s, p50/p95/p99 step/reset, errore, RSS/memory pressure, swap growth, CPU, temperature, PID/thread, backend query latency. Registrare screenshot request rate in test (0%, 10%, 30% delle decisioni come scenari, non dati reali). Confrontare stock e lazy screenshot, persistent lifecycle solo se implementati.

Scegliere il knee della curva throughput/concurrency, non il massimo numero di context. DEFAULT guardrail: zero cross-contamination, <1% infra error, nessuna crescita persistente dello swap, memoria con headroom ~20%, nessuna crescita progressiva di PID/RSS, p95 compatibile con saturazione GPU. Se limite RAM o thermal throttling, ridurre concorrenza; lo swap è fallback d'emergenza, non capacità operativa pianificata.

### 6.3 Isolamento: incognito vs backend

Playwright context non persistente isola cookie, storage e sessione browser; non isola database/server. MiniWoB: stesso seed/goal, context distinti e verifica che una azione su A non alteri B. WebShop: unique session ID per rollout e reset; stesso goal/catalog snapshot per GRPO group. WebArena-Verified: read-only con backend baseline comune; attenzione a tracking, cronologia, contatori e stato implicito, nonché task evaluator che dipende dallo stato iniziale. Una mutazione può influenzare anche un evaluator read-only. Verificare l'isolamento per task, non solo per sito.

Test parallelo: almeno 8 context dello stesso task/seed, controlli su goal e stato iniziale; eseguire percorso di successo solo su A, osservare B–H e verificare che nessuno ottenga reward o stato finale per effetto di A. Ripetere reset e valutazione concorrente con success/failure alternati; controllare session ID e backend read-only invariants. Nessun reset globale mentre altri rollout sono attivi. Se necessario, escludere il task o provisionare backend/namespace/account isolati; non mascherare il problema tramite reset indiscriminati.

**Gate G3:** profilo riproducibile e grafico scaling, concurrency scelta con evidenza, test isolamento passati, soak di almeno 30 min proposto senza leak/OOM/crash; report degli eventuali backend da spostare fuori dal Mac. Non assumere 32/64 context sostenibili finché non misurati.

## 7. Fase 4 — Remote environment protocol (P0/P1)

Riutilizzare interfaccia HTTP lease esistente dove possibile. Contract indicativo (schema da adattare, non API già implementata):

```text
GET  /health
POST /leases                      {task_id, seed, rollout_id}
POST /leases/{lease_id}/reset      {request_id}
POST /leases/{lease_id}/step       {request_id, obs_version, action}
POST /leases/{lease_id}/screenshot {request_id, obs_version}
POST /leases/{lease_id}/release    {request_id}
GET  /metrics                     (solo orchestrator)
```

Response normale: observation text, obs_version, terminal flags, error class, timing, reward e info riservate all'orchestrator. Solo response del tool screenshot contiene bytes immagine, MIME, dimensioni e hash; preferire binary/compression rispetto a base64 sul wire se utile. Il trainer/client proietta esclusivamente i campi policy-visible nel contesto modello. Le immagini per logging viaggiano su canale separato o restano locali.

Requisiti: private tunnel (SSH reverse tunnel o VPN equivalente già autorizzata), autenticazione, binding non pubblico, TLS ove necessario, allowlist degli URL, persistent connections, bounded request sizes, timeout, rate limiting e backpressure. Credenziali in secret/env, non nei log. Request ID idempotente: un retry non deve eseguire due click o due submit; rifiutare obs_version stale e lease scaduti. In caso di outcome incerto, non ripetere mutazioni alla cieca. Eventi di crash/timeout marcati `infra_error`, cancellazione e release in `finally`, recovery del worker. Reward server-side non accessibile tramite tool di navigazione.

Misurare RTT, p50/p95 end-to-end, bandwidth in/out, byte per observation e screenshot, compressione, costo egress, errore e timeouts sotto concorrenza. Confrontare loopback, rete locale e tunnel Vast; se WAN egress/latency dominano, eseguire confronto A/B con env co-locati sul GPU host. I backend dei siti dovrebbero essere vicini ai browser, non sparsi senza necessità.

**Gate G4:** e2e lease→reset→step→screenshot on demand→release, 8/16/32 concorrenti secondo G3, retry idempotente, isolamento, cleanup e connessione autenticata; nessuna immagine nel normale payload verso policy; report latenza e banda.

## 8. Fase 5 — Baseline del modello e task selection (P0/P1)

Scopo: trovare task con segnale RL senza usare SFT. Il checkpoint originale post-trained è la reference policy. Valutare anche step40 Mirage nello stesso harness, solo se tecnicamente compatibile; nessun warm start automatico.

Modalità A: AXTree-only, tool screenshot disabilitato. Modalità B (target): AXTree + screenshot on demand, tutte le azioni sicure. Stessi task, seed, prompt per quanto possibile, budget, sampling e verifier; unica differenza sperimentale è la disponibilità del tool (e prompt/schema conseguente). Includere alcuni task che plausibilmente beneficiano di informazioni visive ma con goal testuale. Nessun screenshot sempre presente nella pipeline target. Un confronto always-on è fuori scope iniziale.

Protocollo proposto:
1. Smoke greedy su 3 task storici e 3–5 task multistep; verificare parsing, risposta testuale, terminazione, action loop e immagini richieste.
2. Screening su ~5–10 istanze per famiglia MiniWoB candidata e ~20–40 goal per ambiente realistico disponibile; usare sampling non greedy per stimare la difficoltà. Non usare il test finale per selezionare task.
3. Per subset promettente: n=8 rollout stocastici per task/seed; ripetere su più seed. Conservare reward raw e intero gruppo, non solo pass@8 aggregato. Se successi zero, aumentare esplorazione/horizon se motivato o usare task più facili nello stesso ambiente; non inventare dense reward in questa fase.
4. Hold-out di seed, intere famiglie e goal ID prima del tuning. Manifest disgiunti, fissati e versionati. Per WebArena distinguere split interno dalla valutazione benchmark ufficiale (subset non è full benchmark).

Metriche: greedy success, pass@1 stimato stocasticamente, pass@8, mean native score, mixed-group fraction, reward variance, screenshot request rate, visual tokens, token/action counts, invalid action, truncation, goal reached vs final success (diagnostico, se misurabile senza alterare scorer), infra errors. Per reward binario, probabilità teorica gruppo misto = 1−p^8−(1−p)^8 assumendo rollout indipendenti; per WebShop monitorare varianza reale del reward continuo, non solo successo binario.

Task selezionati in base a segnale utile e copertura skill, non solo successo facile. Conservare alcuni task quasi risolti per misurare regression; non farli dominare il training. DEFAULT iniziale: almeno due famiglie multistep con gruppi a varianza non nulla; obiettivo operativo proposto >=25% gruppi informativi aggregati in ogni ambiente candidato, da validare con campioni sufficienti e intervalli. Se non raggiunto, report e curriculum adjustment prima di training lungo.

**Gate G5:** tabella baseline per task e split, dataset manifest congelato, failure taxonomy (perception/grounding/planning/execution/termination/infra), decisione sui task e sulla policy iniziale. Nessun training a lungo termine prima di questo gate.

## 9. Fase 6 — Vast.ai: sizing e benchmark GPU (P1)

Non serve GPU server con decine di CPU se gli environment sono remoti, ma Ray/veRL/vLLM, caricamento modelli, preprocessing immagini, optimizer e checkpoint richiedono risorse host. Vast offre macchine con bundle CPU/RAM/GPU, non GPU fisicamente disaggregata. Filtrare offerte correnti per singola GPU, VRAM, CPU effettive, RAM host, disk, driver/CUDA, reliability, regione, bandwidth e costo totale, non solo prezzo GPU.

Candidati: RTX 3090 24 GB (reference economica), RTX A40/A6000 48 GB (ridurre pressione VRAM e offload), eventualmente 4090/5090 se vantaggio misurabile. Shortlist iniziale indicativa: 8–16 vCPU effettive, almeno 32 GB RAM host (preferire 48–64 GB se offload), storage 60–100 GB o dimensionato con manifest checkpoint/cache, connessione EU vicina al Mac se disponibile. Sono ipotesi di sizing, non requisiti comprovati. Verificare quote PID/thread, RAM realmente disponibile e compatibilità kernel; precedenti smoke hanno fallito per RAM/pids anche con GPU sufficiente.

Esempi ricerca non mutante (controllare sintassi/unità del CLI installato):

```bash
vastai search offers 'num_gpus=1 gpu_name=RTX_3090 rentable=True reliability>0.98' --order=dph_total --raw
vastai search offers 'num_gpus=1 gpu_name=RTX_A6000 rentable=True reliability>0.98' --order=dph_total --raw
```

Salvare offer ID, UTC, CPU/RAM/GPU/disk/region, rate compute, storage, egress e cost cap prima della richiesta di autorizzazione. Non creare automaticamente istanze. Prima di pilot: confrontare costo effettivo e throughput per stessa trajectory mix (non solo $/ora). Budget = compute + storage durante run e stop + rete + overhead setup; fermare o distruggere solo dopo checkpoint export verificato e autorizzazione.

**Gate G6:** shortlist con prezzi live, stima budget e opzione raccomandata; approvazione utente prima di spesa. Non spacciare prezzi indicativi precedenti per offerte correnti.

## 10. Fase 7 — veRL multimodale e correttezza del training (P1)

Conservare GRPO e async agent loop. Verificare nel pin veRL/vLLM la gestione multi-turn di immagini in tool response; il supporto esiste upstream ma non è prova di compatibilità con la versione locale. Usare processor/chat template Qwen3.5 multimodale completo; non avviare il servizio con opzione text-only che disabilita vision. Conservare image data, image grid/metadata, token positions, tool call e logprobs allineati lungo tutta la trajectory. Selezionare e pin compatibilità effettiva; se necessario patch minimale e test.

- Model rollout e actor devono condividere tokenizzazione, template, vision preprocessing e limiti contesto; non ricalcolare immagini con preprocessing differente. Verificare logits/logprobs su un piccolo batch controllato e mismatch rollout vs actor, prima e dopo update. Le differenze numeriche ammissibili devono essere misurate e dichiarate (non inventare una soglia assoluta universale).
- Loss mask = 1 esclusivamente sui token campionati dalla policy, inclusa scelta del tool; 0 su system/user prompt, observations, tool outputs, image placeholders e token inseriti/forzati. Preservare fix precedente sul forced thinking budget. Testare normal completion, forced close, truncation, tool error e screenshot; nessun training su testo/immagine dell'environment.
- Usare rollout logprobs dove supportati; rendere esplicito qualsiasi fallback. Non confondere `calculate_log_probs=False` con una verifica di correttezza. Testare advantage, clipping e weight sync; un update deve effettivamente cambiare pesi trainable e mantenere vision funzionante.
- Congelare inizialmente vision encoder (default proposto), documentando parametri trainable/non-trainable e compatibilità con FSDP. Full FT della componente linguistica come continuità del pilot, AdamW iniziale. Muon e LoRA restano opzioni di efficienza dopo baseline stabile, non variabili da cambiare contemporaneamente.
- GRPO group: stesso prompt iniziale/task/seed e stato semantico, rollout IDs distinti; osservazioni successive naturalmente differenti. Generazione concorrente e bounded env pool; processare richieste asincrone senza rendere training off-policy non dichiarato. Versionare policy weights per gruppo/update.
- Infra errors: scartare o rigenerare il gruppo con la stessa policy e seed secondo regola predefinita; non trattarli come normali zero reward; registrare gruppo e costo perso. Invalid actions e timeout imputabili alla policy sono parte del task e non vanno cancellati selettivamente.
- Applicare limiti per episode turns, tool calls, generated tokens, context tokens, visual tokens e wall clock. No silent truncation del reward terminale. Se history overflow, terminate/truncate secondo policy dichiarata; non ricostruire retroattivamente il contesto usato per generare senza riprodurre i token per training.

Configurazione iniziale da validare con profiling (non prescrizione definitiva):

| Parametro | Default proposto |
|---|---|
| Model | Qwen/Qwen3.5-0.8B, original post-trained |
| Algorithm | GRPO |
| Group size | 8 |
| Prompts/update | 4 (32 rollout/update), poi tuning |
| Temperature | 0.8 per rollout, greedy per eval; mantenere sampling fisso nei confronti |
| Learning rate | 1e-6 come riferimento storico, da validare |
| Optimizer | AdamW |
| Precision | bf16 se supportata |
| KL | inizialmente off come pilot storico, loggare drift e rivalutare |
| Browser horizon | 12–20 azioni/task, adattato ai task; uguale per baseline e trained |
| Think budget | 512 come riferimento, misurare truncation; non imporre se incompatibile col tool protocol |
| Max screenshot requests | 4/episode, provvisorio |
| Context/response budget | determinato da token profiling e capacità VRAM, non copiare ciecamente il limite 3072 v1 |
| Vision encoder | frozen, se implementato correttamente |
| Checkpoint / eval | ogni 10 update (default), plus step0 |

Smoke incrementale: 1 rollout text-only; 1 rollout forzato solo per test infrastruttura con screenshot tool (non dato train); 1 mixed group; 1 end-to-end update text-only; 1 update con screenshot tool effettivamente scelto dalla policy o fixture controllata separata; 3 update completi multi-task; checkpoint save/reload e inferenza multimodale. Verificare VRAM peak, CPU RAM, numerical finite, weights sync, logprobs/masks e reward provenance.

**Gate G7:** almeno un update RL corretto su trajectory con immagine e uno senza, nessun token tool/obs allenato, nessun mismatch critico, finite gradients, reward corretti, checkpoint ricaricabile, zero immagini non richieste. Se vision path non funziona, consentire solo pilot text-only dichiarato; non fingere v2 on-demand completa.

## 11. Fase 8 — Throughput tuning e confronto 24 GB vs 48 GB (P1)

Saturare GPU con rollout concorrenti, continuous batching e richieste asincrone. Environment concurrency non è uguale al batch size GPU; mantenere una coda controllata di rollout ready, sovrapporre attese browser e generation, evitare barrier inutili intra-rollout, ma non cambiare algoritmo senza decisione esplicita.

Profilare separatamente rollout generation, waiting env/queue, image preprocessing/transfer, prefill/decode, actor logprob/entropy, update_actor, optimizer offload, checkpoint e weight sync. Utilizzare `nvidia-smi`/GPU telemetry e metriche vLLM (running/waiting requests, KV cache, prefill/decode throughput). GPU utilization durante rollout e durante update vanno riportate separatamente: GPU idle durante una transizione non implica necessariamente env bottleneck. La precedente ottimizzazione ha spostato il collo di bottiglia da rollout a update_actor/offload.

Benchmark controllato: stesso modello e mixture, stesso budget e n; confrontare (a) 24 GB offload-on, (b) 48 GB offload-off se entra, (c) dynamic token batching/entropy chunking dove supportato. Misurare almeno 3 step dopo warm-up per config, se budget approvato. Non presumere offload-off possibile con input multimodali. Monitorare picchi e headroom; no OOM. Solo dopo valutare Muon/LoRA come esperimenti separati con stesso budget.

Metriche principali: useful mixed groups/hour, valid rollouts/hour, generated tokens/s, seconds/update, cost/1,000 valid rollouts, cost/mixed group, native success improvement per GPU-hour. Cost/rollout = costo totale run / valid rollouts; mostrare anche costo degli errori. DEFAULT target diagnostico: env wait <20% del wall time di rollout e GPU non cronicamente affamata di richieste; se non raggiunto, usare profiler per decidere se aumentare context o ottimizzare rete/browser, non aumentare indiscriminatamente il batch.

**Gate G8:** configurazione raccomandata motivata da costo e throughput, non solo VRAM o util GPU. Report dei bottleneck rimasti, incluse differenze hardware.

## 12. Fase 9 — Pilot RL e curriculum (P1/P2)

Prima di run, fissare config e budget approvati. Usare il checkpoint originale post-trained, a meno che baseline G5 dimostri motivo per warm start da step40; se si testa warm start, tenerlo come run separata. Curriculum task difficulty-aware: proposta iniziale 30% MiniWoB esteso, 40% WebShop Small, 30% WebArena-Verified, soltanto se tutti e tre hanno gruppi informativi. Se WebArena non fornisce segnale, ridurre o azzerare temporaneamente la quota, documentando motivo e nuova mixture. Con soli 4 prompt/update la mixture è una distribuzione nel tempo, non percentuale esatta di ogni batch.

Pilot proposto: 10 update → eval/diagnosi → 20 update se stabile → 40/60 soltanto dopo decisione basata sui risultati e budget autorizzato. Non inseguire reward di training rumoroso. Per ogni checkpoint salvare train/validation score per ambiente, mix, number of samples, screenshot use, truncation, action errors, infra failures, timing, GPU/CPU telemetry. Registrare reward distribution per gruppo e frazione di gruppi informativi.

Stop/go: interrompere in caso di OOM ripetuti, contamination, reward exploit, mismatch tra rollout e actor, image leakage, regression sostanziale o nessun segnale utile persistente. Valutare task multistep e generalizzazione, non soltanto click-button. Non cambiare contemporaneamente reward, action space, prompt e optimizer a metà comparazione: creare nuova run identificabile. Nessun auto-prolungamento oltre budget.

Checkpoint: salvare full checkpoint per resume esatto e export HF completo (incluso processor/config/vision); checksum e copia locale prima di stop/destroy, verificare reload e una inference reale. Documentare se resume è con optimizer reset. Evitare di perdere di nuovo optimizer states senza decisione consapevole.

**Gate G9:** report step0 vs trained su validation fissa, CI/paired outcomes, confronto task multistep, errori/efficienza e costi; decisione esplicita su ulteriore training. Non promuovere checkpoint solo per aumento train reward.

## 13. Evaluation finale e generalizzazione (P1/P2)

Separare train, validation, held-out test prima del pilot. Proposta di dimensionamento da adattare ai task effettivi: mantenere storico 300 episodi MiniWoB (solo regression, già usati nel progetto), nuovo held-out MiniWoB con seed/famiglie non usati, ~50–100 goal WebShop indipendenti, ~30–50 WebArena-Verified task held-out. Conservare 15–30 task reali read-only non usati per tuning come external test separato, incluse ricerche Wikipedia; verificatore robusto (non solo substring URL). Siti live non fanno parte del training RL iniziale. Blocchi esterni/CAPTCHA/errori rete separati da failure policy. Non dichiarare performance ufficiali WebArena da un subset.

Stessa policy/action contract e budget per confronti; greedy e/o sampling esplicitati. Run per task/seed appaiate, riportare raw denominatori, CI e paired differences. McNemar esatto per successi binari appaiati; bootstrap appaiato per score continui e differenze, con clustering per task family/goal se più repliche correlate. Non trattare 100 seed dello stesso template come 100 famiglie indipendenti. Evaluation finale untouched; non ripetere tuning sul test.

| Metric | Significato |
|---|---|
| Native episodic reward | Valore del verifier ufficiale |
| Exact success rate | Definizione di successo del benchmark |
| Goal reached vs final success | Diagnostica drift/termination, dove misurabile |
| Multistep success by horizon | Capacità composizionale |
| Unseen family/site success | Generalizzazione |
| Action validity / recovery | Robustezza |
| Screenshot request rate / visual tokens | Utilizzo adattivo della visione |
| Tokens, actions, latency per success | Efficienza del prodotto |
| Infra failure rate | Affidabilità del sistema, separata dalla policy |
| Cost per valid rollout / useful group | Efficienza del training |

Success criterion proposto: evidenza di miglioramento rispetto al modello originale **su task multistep held-out nella stessa architettura**, con errori infra sotto controllo e senza regressioni sostanziali nelle skill atomiche. Generalizzazione web live è un obiettivo distinto: nessuna promessa di percentuale prima della baseline. Se AXTree-only è altrettanto efficace e più economico, conservarlo come opzione di deployment; il target on-demand resta disponibile.

## 14. Workstreams, dipendenze e ordine di esecuzione

| ID | Workstream | Dipendenze | Output |
|---|---|---|---|
| W0 | Freeze/inventory | — | manifest + branch v2 |
| W1 | BrowserGym native obs/actions + screenshot tool | W0 | G1, unit/e2e tests |
| W2 | MiniWoB esteso + WebShop + WebArena-Verified | W0; W1 per integrazione | G2, task manifests |
| W3 | Mac benchmark e pool | W1; W2 per carico realistico | G3, scaling report |
| W4 | Remote protocol | W1, W3 | G4, tunnel/e2e |
| W5 | Baseline screening | W1, W2 | G5, train/eval splits |
| W6 | Vast offers/sizing | W0; W3/W4 metrics | G6, approval request |
| W7 | veRL multimodal smoke | W1, W4, W6 approval | G7, training correctness |
| W8 | GPU throughput | W7 | G8, cost profile |
| W9 | Pilot RL + held-out eval | W5, W7, W8, approved budget | G9, report + checkpoint |

W1/W2/W3 e preparazione W7 possono procedere in parallelo rispettando ownership; nessun lavoro duplicato o modifica simultanea degli stessi file senza coordinamento. Prima milestone locale: BrowserGym stock AXTree + screenshot on-demand, 3 famiglie storiche + nuove famiglie MiniWoB, WebShop Small smoke e Mac scaling. WebArena deploy in parallelo dopo inventory. Solo dopo passare a spesa cloud. Non aspettare una ottimizzazione completa del Mac per ottenere i primi risultati funzionali.

## 15. Deliverables obbligatori e reporting

Nomi indicativi da adattare al repo:

```text
SPEC_V2.md / README.md                 # architettura e setup
configs/v2/{env,rollout,train}.yaml    # versionati
manifests/{versions,tasks,splits}.json # provenance
scripts/v2/bench_env_pool.py              # scaling
scripts/eval_policy.py                 # paired eval
scripts/profile_training.py            # throughput
results/v2/{baseline,pilot,infra}/     # raw JSONL/CSV + summary
runs/<run_id>/                        # configs, logs, checkpoints
```

Per ogni episodio: run_id, policy checkpoint/hash, task ID, seed, split, group/rollout ID, action/observation timestamps, prompt/obs hash e trace sanitizzata, request IDs, tool action raw/parsed/executed, screenshot requested/captured/transferred/model-visible, visual/text tokens, raw reward, verifier version, terminated/truncated, error class, time breakdown. Immagini salvate come artefatti separati con hash, non nei log JSONL in base64. Non salvare segreti/PII. Versionare manifest, raw records e report; report giornaliero sintetico con next action e blocker. Aggiornare DIARY/TODO/STATUS senza cancellare la storia precedente.

Definition of done: test automatici (parser, observation, screenshot gate, task adapter/reward, state isolation, lease lifecycle, loss mask, checkpoint reload), smoke e2e riproducibili, baseline/eval raw data, profiling e costo documentati. Ogni gate riportato PASS/FAIL/BLOCKED con evidenza, commit, comando e output path. Nessun risultato stimato presentato come misurato.

## 16. Prime istruzioni eseguibili per il coordinatore

1. Assegnare inventory/freeze e integrazione BrowserGym stock; non toccare la demo live senza idle gate.
2. Implementare il contratto AXTree + `get_screenshot()` con test di assenza immagini automatiche. Prima dei siti complessi, provare i 3 task storici e verificare reward nativo.
3. In parallelo, inventariare i task MiniWoB, installare WebShop Small e verificare il package WebArena-Verified; scegliere un backend read-only con footprint contenuto. Nessun sito custom.
4. Preparare benchmark Mac stock, ottenere autorizzazione per fermare soltanto workload individuati, misurare 1→8→16→32→48→64 context secondo stabilità e ottimizzare soltanto bottleneck misurati.
5. Validare isolamento con stesso seed/goal e sessioni distinte. Preparare protocollo remoto e smoke locale.
6. Eseguire baseline originale con e senza tool screenshot, screening pass@8/varianza reward; congelare split e curriculum. Conservare step40 come confronto.
7. Presentare al proprietario del progetto: stato gate G0–G5, throughput, task pronti, shortlist Vast con budget e rischi. Richiedere approvazione prima di rental e pilot.
8. Dopo approvazione: smoke RL multimodale, confronto throughput/costo GPU, pilot 10–20 update, report e decisione prima di proseguire.

## 17. Fonti e punti ancora da verificare

Contesto di progetto: DIARY.md (soprattutto righe 42–90), STATUS.log (ultime righe 50–58), decisioni utente del 24/11/2026. I risultati e numeri storici derivano da quei log, non da nuove esecuzioni.

Riferimenti upstream consultati il 24/11/2026:
- BrowserGym repository: https://github.com/ServiceNow/BrowserGym
- BrowserGym action space: https://browsergym.readthedocs.io/latest/core/action_space.html
- BrowserGym env implementation (observation extraction, validation, lifecycle): https://github.com/ServiceNow/BrowserGym/blob/main/browsergym/core/src/browsergym/core/env.py
- BrowserGym WebArena-Verified integration: https://github.com/ServiceNow/BrowserGym/tree/main/browsergym/webarena_verified
- WebArena-Verified: https://github.com/ServiceNow/webarena-verified
- Environment control: https://servicenow.github.io/webarena-verified/1.1.1/environments/environment_control/
- WebShop: https://github.com/princeton-nlp/WebShop (small setup, native scorer/session semantics da verificare nel pin)
- Playwright BrowserContext: https://playwright.dev/python/docs/api/class-browsercontext
- Qwen3.5-0.8B: https://huggingface.co/Qwen/Qwen3.5-0.8B
- veRL multi-turn tool loop: https://github.com/verl-project/verl/blob/main/verl/experimental/agent_loop/tool_agent_loop.py
- Vast offer search: https://github.com/vast-ai/docs/blob/main/api-reference/openapi/yaml/search_offers.yaml

**Limiti e decisioni proposte:** non è stato ispezionato il repository locale né eseguito alcun nuovo benchmark; le macchine e le offerte Vast non sono state interrogate. Le quote di curriculum, budget di turn/screenshot, soglie operative, numeri di task, configurazioni GPU e gate quantitativi sono valori iniziali proposti, da verificare e modificare esplicitamente sulla base delle misure. La scelta di BrowserGym stock come reference, una azione per decisione, vision encoder frozen e partenza da modello post-trained originale sono raccomandazioni tecniche, non risultati sperimentali. Compatibilità versioni, API esatte, RAM backend, reward isolation, overhead WAN e VRAM multimodale rimangono i principali blocker tecnici potenziali.
