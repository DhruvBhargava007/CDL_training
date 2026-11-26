Raw Parquet logs go here, one file per attempt. Never commit them.

- `record`: `data/<timestamp>/attempt_NNN.parquet`
- `study.session`: `data/sessions/<participant code>/<timestamp>/` with `session.json` and, per attempt,
  `attempt_NNN.parquet` and `attempt_NNN.json` (score).

Parquet schema metadata (JSON values):
- `hello`, `configs`, `events`: plugin handshake, vehicle geometry, game and score events
- `attempt`: game and plugin version, device, notes or participant code. Files recorded before this key
  existed are still readable: versions are derived from `hello`, other fields are absent.

Session files add the columns `segment` (increments at each checkpoint reload) and `event`.
Paused frames inside an attempt are logged; frames while waiting for a reload are not.
Participants are identified only by a code such as P001. Keep any code-to-person list outside this repository.
