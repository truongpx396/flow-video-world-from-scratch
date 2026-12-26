# Contract: Live Demo

`flowworld play` starts a local server and opens one page. The page shows the world, plays sound, reads the keyboard, and displays frame rate and response delay (FR-046, SC-006). It works the same on a remote GPU through a forwarded port.

- `GET /` returns the page. It is one readable file with no build step.
- `GET /ws` is a WebSocket. The server listens on `127.0.0.1` unless `--host` is given.

| Direction | Message | Content |
|---|---|---|
| Page → server | `{"type":"action","id":17,"action":"left"}` | sent when the pressed key changes |
| Page → server | `{"type":"reset","seed":3}` | start a new world |
| Server → page | `{"type":"hello","size":32,"fps_target":10,"actions":[…],"audio_rate":16000,"world":"…"}` | first message. `audio_rate` is `null` without sound. `world` names the model |
| Server → page | binary frame | 16-byte header (`frame_index`, `last_action_id`, `image_bytes`, `audio_bytes`, each a little-endian `uint32`), then a PNG image, then 16-bit mono audio |
| Server → page | `{"type":"stats","fps":14.2,"model_ms":58,"scene":"white: top left, …"}` | once per second. `scene` says in words what can be seen |
| Server → page | `{"type":"error","message":"…"}` | the world stopped, and why |

- Messages that do not follow this table are ignored. A page from another website cannot connect.
- The model produces one frame at a time and uses the newest action it has.
- **Response delay** is the time from the key press to the first displayed frame whose `last_action_id` matches. The page measures it, so it includes everything the player feels.
- **Frame rate** is the average over the last 5 seconds. The report card records the median over 60 seconds.
- If the model is slower than the target, the demo slows down and says so. It never skips frames silently.
- **Sound:** the audio of a frame is what happened since the frame before it. So a tone is heard up to one frame after its impact is seen, and the exact timing is measured on saved clips, not in the demo. Browsers allow sound only after the first key or click.
- **Accessibility (FR-065):** the page names the current action in text, describes the scene in words, and shows a visual mark at each impact sound.
