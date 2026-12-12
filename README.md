# nueromotor-lab

Neuromotor Rhythm Lab is an interactive bimanual motor-coordination and polyrhythm training environment for keyboard and touch input.

## Application

The main application is [`Neuromotor-juice-1.html`](./Neuromotor-juice-1.html). It brings together six views: Dashboard, Training Workspace, Modules, Performance Analytics, Agent Execution Workspace, and System Parameters.

## Application screenshots

### Polyrhythmic Training Workspace

The interactive workspace for bimanual patterns, tempo, accent displacement, and synchronized left/right timing.

![Polyrhythmic Training Workspace showing the 2 Against 3 Independence exercise and the 4:3 cycle visualization](./docs/images/workspace-polyrhythm.webp)

### Layered Procedural Music Engine

The compositional view separates rhythmic foundation, polyrhythmic layering, accent and groove, and musical arrangement.

![Procedural Music Engine with rhythmic foundation, polyrhythmic layer, accent and groove, and musical arrangement](./docs/images/procedural-music-layers.webp)

### Longitudinal Analytics

A session-level view of timing deviation and variability metrics across recorded sessions.

![Longitudinal analytics dashboard with mean timing error, standard deviation, coefficient of variation, and a timing trace](./docs/images/longitudinal-analytics.webp)

### Agent Execution Workspace

The orchestration view exposes the workflow objective, the orchestrator, and nine specialized agents.

![Agent Execution Workspace showing the orchestrator and nine specialized agents](./docs/images/agent-execution-workspace.webp)

### Capabilities

- L/R response capture, stimulus matching, timing telemetry, and session analysis.
- Polyrhythmic visualization and deterministic procedural pattern generation, including ratio, subdivision, phase, accents, transformations, and seeded output.
- Layered procedural music, groove evolution, and modular audio composition.
- Motor/timing feature engineering, a 34-dimensional canonical schema contract, and an applied feature-selection walkthrough.
- Guarded adaptive proposals using eight-event windows, personal baselines, cooldown/hysteresis, RPE constraints, and an experimental LinUCB 8D contextual bandit.
- Multi-agent workspace with one orchestrator, nine specialist agents, local shared-tool orchestration, an audit log, and human-approved deliverables.
- Accessibility controls for contrast, touch target size, interface scale, input binding, and timing tolerance.

## Run locally

No build step or backend is needed for the main local workflows. Open `Neuromotor-juice-1.html` in a modern browser.

For WebAssembly and browser features that work more consistently under an HTTP origin, serve the repository directory locally, for example:

```bash
python -m http.server 8000
```

Then open `http://localhost:8000/Neuromotor-juice-1.html`.

Inter and Roboto Mono fonts and ONNX Runtime Web are loaded from external CDNs. ONNX Runtime is requested on demand.

## ML/DL inference boundary

The canonical inference contract expects 34 finite feature values and schema hash `67326705e20d59ba`. ONNX inference requires compatible model artifacts plus `window.NRL_INTELLIGENCE_ADAPTER.extractSessionFeatures()` returning the exact schema/hash contract. Without that parity, inference is deliberately paused; heuristic browser previews are not submitted as trained-model inputs.

ONNX model weights are not included in this repository. The feature-selection walkthrough illustrates candidate variables; its controls do not train or refit a model in the browser. Embedded model metrics are static metadata, not a live validation run on the user's local data.

## Data and scientific boundaries

Session data, procedural settings, and adaptive state are stored in browser `localStorage`; this release has no server synchronization. The Agent Tool Registry describes logical capabilities implemented through local JavaScript functions, not connected external services.

The application reports behavioral measurements and computational indicators, not diagnosis. L/R asymmetry reflects assigned input channels, not cerebral hemisphere activity. Within-session variability is not a direct clinical measure of neuromuscular fatigue.

See [`docs/ML-DL-AGENTS.md`](./docs/ML-DL-AGENTS.md) for the detailed event/feature contract, ONNX integration requirements, adaptive controller, agent topology, procedural music engines, and validation checklist.
