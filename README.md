# tipp

Terrible Image Processing Pipeline: a pluggable image processing pipeline.

Frames (numpy RGB images) flow between **blocks**. Each block is made by a **plugin** from
a config: sources produce frames, filters change them, and sinks consume them. Blocks are
grouped into **pipelines**. Each pipeline declares its input and output ports, with their
width, height and fps, in a **patchbay**. Connections link outputs to inputs, within a
pipeline or between pipelines, and are checked at startup.

```yaml
pipelines:
  - id: camera
    blocks:
      pattern: {plugin: test_pattern, config: {output: pattern.out}}
    patchbay:
      outputs: {pattern.out: {width: 64, height: 8, fps: 30}}
  - id: display
    blocks:
      paint:
        plugin: red
        config: {input: video.in, output: video.out}   # fixed while running
        runtime_config: {color: [255, 80, 0]}          # can change while running
      sink:  {plugin: "null", config: {inputs: video.done}}
    patchbay:
      inputs:  {video.in: {width: 64, height: 8}, video.done: {}}
      outputs: {video.out: {width: 64, height: 8}}
      connections: {video.out: video.done}
patchbay:
  connections:
    camera.pattern.out: display.video.in
```

## Run it

With [uv](https://docs.astral.sh/uv/):

```sh
uv sync
uv run tipp plugins                        # available plugins and their options
uv run tipp run config/pipeline.yaml       # until Ctrl-C
```

With Docker:

```sh
docker build -t tipp .
docker run --rm tipp                                   # runs the bundled example config
docker run --rm -v "$PWD/config:/config:ro" tipp       # runs your config/pipeline.yaml
docker run --rm tipp plugins
```

With Docker Compose, light a WLED strip with a rainbow. First set your WLED's `host` and LED
count in [`config/wled.yaml`](config/wled.yaml):

```sh
docker compose up --build                         # Ctrl-C to stop; -d to run in the background
CONFIG=pipeline.yaml docker compose up --build    # any other file in ./config
```

`docker stop` shuts tipp down cleanly. The image runs as an unprivileged user. Sending to
devices on your LAN, such as a WLED over UDP, works from Docker's default network.

## Docs

- [Configuration](docs/configuration.md): pipelines, ports, specs and connections
- [Built-in plugins](docs/plugins.md): `test_pattern`, `rainbow`, `red`, `null`, `wled` and their options
- [Writing plugins and blocks](docs/writing-plugins.md): the lifecycle, binding ports,
  the scoped patchbay, frames, configs, and a complete example

## Development

```sh
uv run pytest
uv run ty check
```

`testing/` holds experiments, such as the original WLED client (`testing/wled.py`). The
`wled` plugin replaces its UDP half.
