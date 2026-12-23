# Ambient beds

Quiet beds mixed under the voice (see `purffle_shorts/ambience.py`). Every file is a CC0 / public-domain recording
from Wikimedia Commons, stored here (not downloaded at build time) and checked against `SHA256SUMS` when the
Docker image is built. The licence was read on each file's own Commons page, not taken from a label (checked
2026-12-23). `stream.wav` (20 MB) and `sea.ogg` (17 MB) are plain git blobs: GitHub refuses LFS uploads to a public fork.

| File | Commons page | Author | Licence on the page |
|---|---|---|---|
| `temple.ogg` | File:Windglockenspiel.Koshi.ogg | Membeth (uploader and author) | CC0 |
| `stream.wav` | File:433589 jackthemurray stream-river-water-up-close.wav | jackthemurray | `{{cc-zero}}` (CC0) |
| `forest.ogg` | File:20090610 0 ambience.ogg | nille (via PDSounds.org) | `PD-author` (nille), public domain |
| `sea.ogg` | File:Waves.ogg | Dsw4 (own work, recorded fall 2008 on the shore of Lake Ontario, Webster NY) | `{{PD-self}}`, public domain; uploaded by the author, never challenged |

`sea.ogg` replaces "Ocean Waves on a Tropical Beach.ogg", which Commons deleted on 2026-12-02 under a deletion request
covering its uploader's files. Wind is synthesised in code and needs no file.
