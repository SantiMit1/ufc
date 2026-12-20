"""Command: precompute lightweight static JSON for the web API."""
from pathlib import Path

from cli._common import resolve_paths


def handle_data_precompute_web(args):
    fights_path, cache_path, _dataset, model_path, features_path = resolve_paths(args)
    upcoming_path = cache_path.parent / "upcoming_event.json"
    out_dir = (
        Path(args.out_dir)
        if getattr(args, "out_dir", None)
        else cache_path.parent / "web_static"
    )

    from web.precompute import run

    run(
        fights_path,
        cache_path,
        model_path,
        features_path,
        upcoming_path,
        out_dir,
    )
    return 0
