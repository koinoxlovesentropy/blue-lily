# blue-lily

An arc of light strikes the horizon, the sun comes up, and a meadow of blue spider lilies opens with it.
A seamless loop in Python, numpy and GLSL (moderngl), no 3D engine and no image files.

<img src="cover.jpg" width="320" alt="blue-lily">

The tallest lily catches the light first. Then the light rolls over the meadow and the others open
behind it, and at noon gold runs through the veins of the petals. They only bloom in daylight: when
the sun goes down they close and breathe out their gold, which winds itself into the arc again.

## Run

```
pip install -r requirements.txt
python blue_lily.py                         # live preview, space restarts, esc quits
python blue_lily.py --snap 0,1.2,7.4        # save frames as PNG to ./snaps
python blue_lily.py --video blue_lily.mp4   # render the full 15.8 s loop (needs ffmpeg)
```

Needs a GPU with OpenGL 4.3, so it won't run on macOS. Only tested on Windows with an NVIDIA
card. The music, the lyrics and the scrolling code in the Instagram version aren't part of this,
and the picture sits a bit lower because of that.

## How it works

One lily is six florets with six petals each, plus the long stamens. A petal is a flat strip that
the vertex shader curls, so opening a flower only means changing one number. The 210 lilies of the
meadow are copies of the main one with their own size, turn and time to open.

The drawn look comes from the shading. Every petal has three flat tones with hard edges, an ink line
that gets heavier near the throat, a brushed highlight, and a thin golden edge on the side of the sun.

For the shafts of light, every pixel looks towards the sun and counts how much of it is covered.
Three rings of shafts with different widths go on top, gold near the sun and light blue further out.

About 220,000 grains carry the gold. Each one knows its place on a flower and its place on the arc,
so the closing flowers can turn into the arc without anything being swapped.

Nothing is simulated. Every frame depends only on its time, and the last one runs into the first.

## License

[PolyForm Noncommercial 1.0.0](LICENSE). Run it, learn from it, change it and share it, but not for
anything commercial, and keep the notice at the top of the license.
