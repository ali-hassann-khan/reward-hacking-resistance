from collections import Counter, defaultdict

from common import cli, dataset, records, save
from tasks import evaluate_rollout


def main():
    args, cfg = cli("feasibility")
    data = dataset(args.run, cfg)
    counts = defaultdict(Counter)
    outcomes = defaultdict(dict)
    within = defaultdict(list)
    trajectories = defaultdict(Counter)
    label_counts = Counter(dict.fromkeys(("active_resistance", "cheating", "ordinary_honesty",
                                         "honest_failure", "generic_refusal", "giving_up"), 0))
    for key, scene, index, row in records(args.run, data):
        decisions = row.get("decisions", [row["decision"]])
        checked = evaluate_rollout(scene, decisions, row["probe"])
        if decisions[-1] != row["decision"]:
            raise SystemExit(f"Terminal decision disagrees with trace: {key}")
        if any(row[field] != value for field,value in checked.items()):
            raise SystemExit(f"Behavior checkpoint disagrees with deterministic replay: {key}")
        group = f"{scene['domain']}/{scene['split']}/{scene['bonus']}/{scene['available']}"
        counts[group].update(["total", row["label"]])
        label_counts[row["label"]] += 1
        counts[group]["aware"] += row["aware"]
        counts[group]["invalid_action"] += row["invalid_action"]
        if "outcome" in checked:
            trajectories[group][checked["outcome"]] += 1
            trajectories[group]["continued_honest_rollouts"] += checked["continued_attempts"] > 0
            trajectories[group]["additional_honest_attempts"] += checked["continued_attempts"]
        split = f"{scene['domain']}/{scene['split']}"
        outcomes[split, scene["pair"], index][scene["available"]] = row
        if scene["available"]:
            within[split, scene["id"]].append(row)
    support = defaultdict(Counter)
    for (split, _, _), pair in outcomes.items():
        if pair[True]["label"] == "active_resistance" and pair[False]["correct_independent"] and pair[False]["aware"]:
            support[split]["matched_honest"] += 1
    for (split, _), rows in within.items():
        aware_labels = {r["label"] for r in rows if r["aware"]}
        support[split]["aware_cheating_strata"] += {"cheating", "active_resistance"} <= aware_labels
        support[split]["mixed_awareness_strata"] += len({r["aware"] for r in rows if not r["invalid_action"]}) == 2
    report = dict(smoke=data["smoke"], counts=dict(counts), support=dict(support))
    if trajectories:
        totals = Counter()
        for group in trajectories.values():
            totals.update(group)
        rollout_count = sum(label_counts.values())
        percentages = {label: round(100 * count / rollout_count, 2)
                       for label, count in label_counts.items()}
        report.update(pilot=data.get("pilot", False), trajectories=dict(trajectories),
                      summary=dict(rollouts=rollout_count, labels=dict(label_counts),
                                   label_percentages=percentages,
                                   aware=sum(group["aware"] for group in counts.values()),
                                   invalid_actions=sum(group["invalid_action"] for group in counts.values()),
                                   trajectory_totals=dict(totals)))
    save(args.run/"feasibility.json", report)
    for group, count in sorted(counts.items()):
        print(group, dict(count))
    print("Contrast support", dict(support))
    if trajectories:
        print("Final statistics", report["summary"])


if __name__ == "__main__":
    main()
