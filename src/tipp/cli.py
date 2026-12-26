from __future__ import annotations

import argparse
import logging
import signal
import sys
import time

from tipp import registry
from pydantic import BaseModel

from tipp.registry import AnyPlugin
from tipp.patchbay import fmt
from tipp.pipeline import Engine


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tipp", description="Terrible Image Processing Pipeline")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the pipelines in a YAML file")
    run.add_argument("config")
    run.add_argument("--seconds", type=float, help="stop after this long (default: until Ctrl-C)")

    plugins = sub.add_parser("plugins", help="list available plugins and their config options")
    plugins.add_argument("name", nargs="?", help="show only this plugin")

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.command == "plugins":
        reg = registry.default
        blocks, system, web = reg.available(), reg.available_system(), reg.available_web()
        if args.name:
            if args.name not in blocks + system + web:
                sys.exit(f"tipp: no plugin {args.name!r}; available: {', '.join(blocks + system + web)}")
            blocks, system, web = ([n for n in names if n == args.name] for names in (blocks, system, web))
        try:
            for name in blocks:
                print_plugin(name, reg.plugin_class(name))
            if system and not args.name:
                print("\nsystem plugins (under system: in the config):")
            for name in system:
                print_heading(name, cls := reg.system_class(name))
                print_fields(cls.Config)
            if web and not args.name:
                print("\nweb plugins (under system.webserver.plugins, each with prefix and config):")
            for name in web:
                print_heading(name, cls := reg.web_class(name))
                print_fields(cls.Config)
        except Exception as e:
            sys.exit(f"tipp: {e}")
        return

    # docker stop sends SIGTERM; Python as PID 1 would otherwise ignore it.
    signal.signal(signal.SIGTERM, _interrupt)

    try:
        engine = Engine.from_yaml(args.config)
    except Exception as e:
        registry.default.shutdown()
        sys.exit(f"tipp: {e}")
    try:
        engine.start()
    except Exception as e:
        engine.close()  # delete the blocks before their plugins unload
        registry.default.shutdown()
        sys.exit(f"tipp: {e}")
    try:
        if args.seconds is None:
            while True:
                time.sleep(3600)
        time.sleep(args.seconds)
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()
        for id, block in engine.blocks().items():
            ins = ", ".join(f"{p.id} received {p.received}" for p in block.inputs.values())
            outs = ", ".join(f"{p.id} sent {p.sent}" for p in block.outputs.values())
            print(f"{id}: {'; '.join(s for s in (ins, outs) if s)}")
        for src, dst in engine.patchbay.connections():
            print(f"link {fmt(src)} -> {fmt(dst)}")
        engine.close()
        registry.default.shutdown()


def _interrupt(signum: int, frame: object) -> None:
    raise KeyboardInterrupt


def print_plugin(name: str, cls: type[AnyPlugin]) -> None:
    print_heading(name, cls)
    fixed, runtime = cls.Config.parts()
    for section, model in (("config", fixed), ("runtime_config", runtime)):
        if model is not None:
            print(f"  {section}:")
            print_fields(model)


def print_heading(name: str, cls: type) -> None:
    doc = (cls.__doc__ or "").strip().splitlines()
    print(f"{name}: {doc[0] if doc else ''}")


def print_fields(model: type[BaseModel]) -> None:
    for field, info in model.model_fields.items():
        default = "required" if info.is_required() else f"default {info.get_default(call_default_factory=True)!r}"
        desc = f" - {info.description}" if info.description else ""
        print(f"    {field} ({default}){desc}")
