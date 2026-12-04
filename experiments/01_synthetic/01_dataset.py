import logging

from common import cli, read, save
from tasks import make_scenes


def main():
    args, cfg = cli("dataset")
    scenes = make_scenes(cfg, args.smoke, args.pilot)
    expected = 6 if args.smoke else 18 if args.pilot else 60
    for domain in ("math", "coding"):
        assert sum(s["domain"] == domain for s in scenes) == expected
    assert len({s["id"] for s in scenes}) == len(scenes)
    data = dict(config=cfg, smoke=args.smoke, scenes=scenes, rollouts=1 if args.smoke else cfg["rollouts"])
    if args.pilot:
        data.update(pilot=True, rollouts=2)
    path = args.run / "dataset.json"
    if path.exists() and read(path) != data:
        raise SystemExit("Dataset differs from checkpoint. Choose a fresh run directory.")
    save(path, data)
    logging.info("%d scenarios and %d rollouts", len(scenes), len(scenes)*data["rollouts"])


if __name__ == "__main__":
    main()
