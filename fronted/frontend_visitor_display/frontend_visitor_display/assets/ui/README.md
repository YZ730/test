# Image button assets

Place the final PNG button artwork in this directory with these exact names:

- `button-game.png`
- `button-story.png`
- `button-ar.png`
- `button-replay.png`
- `button-home.png`
- `button-capture.png`

The frontend references these files from the site root, for example
`/assets/ui/button-game.png`. The current visitor display is expected to run at
the domain root. If it is later served from a sub-path, update the image `src`
values or generate them from server-side/static-base configuration.

Recommended artwork: consistent canvas ratio such as 600 x 220 PNG, cropped to
avoid large transparent margins.
