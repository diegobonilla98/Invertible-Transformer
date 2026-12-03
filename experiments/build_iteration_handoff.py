import json
import subprocess
from collections import defaultdict
from pathlib import Path, PurePosixPath
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "research" / "EXPERIMENTS_FIRST_ITERATION.md"
MARKER = "<!-- Generated first-iteration evidence index -->"


def link(path, label=None):
    source = PurePosixPath(path)
    target = source.relative_to("research") if source.parts[0] == "research" else PurePosixPath("..", source)
    name = source.name if label is None else label
    return f"[{name}]({quote(str(target), safe='/.-_')})"


def item_links(entries, width=5):
    return ["- " + " · ".join(entries[start:start + width]) for start in range(0, len(entries), width)]


def inventory(tracked, prefix, group=True):
    files = [path for path in tracked if path.startswith(prefix)]
    if not group:
        return item_links([link(path, path[len(prefix):]) for path in files])
    groups = defaultdict(list)
    for path in files:
        suffix = path[len(prefix):]
        folder, separator, filename = suffix.partition("/")
        if separator:
            groups[folder].append(link(path, filename))
        else:
            groups["Top-level records"].append(link(path))
    lines = []
    for folder in sorted(groups, key=str.casefold):
        entries = groups[folder]
        lines.extend([f"### {folder}", "", *item_links(entries), ""])
    return lines


def candidate_lines(records):
    lines = []
    for record in records:
        identifier = record["id"]
        details = [record[key] for key in ("definition", "inverse", "decision") if record.get(key)]
        invariants = record.get("invariants", [])
        if invariants:
            details.append("Invariants include " + ", ".join(invariants) + ".")
        attachments = [link(record[key], key.capitalize()) for key in ("source", "proof", "evidence")
                       if record.get(key)]
        attachments.extend(link(name) for name in record.get("related_evidence", []))
        parent = f" From {record['parent']}." if record.get("parent") else ""
        normalized = [value if value.endswith((".", "!", "?")) else value + "." for value in details]
        lines.append(f"- **{identifier}**{parent} {' '.join(normalized)} {' · '.join(attachments)}".rstrip())
    return lines


def appendix(tracked, registry, log):
    result_count = sum(path.startswith("experiments/results/") for path in tracked)
    script_count = sum(path.startswith("experiments/") and path.endswith(".py") for path in tracked)
    proof_count = sum(path.startswith("proofs/") for path in tracked)
    cycles = log.count("\n## Cycle ")
    summary = (f"The indexed checkpoint contains {cycles} research cycles, {len(registry)} candidate records, "
               f"{result_count} result files, {script_count} experiment scripts and {proof_count} proof files.")
    cycle_text = log.split("\n", 1)[1].strip()
    cycle_text = cycle_text.replace("\n## Cycle ", "\n### Cycle ")
    if cycle_text.startswith("## Cycle "):
        cycle_text = "#" + cycle_text
    return "\n".join([
        summary, "", "## Chronological experiments and decisions", "", cycle_text, "",
        "## Candidate families, their theory and evidence", "", *candidate_lines(registry), "",
        "## Complete result archive", "", *inventory(tracked, "experiments/results/"), "",
        "## Executable experiment source", "", *item_links([link(path, path.removeprefix("experiments/"))
                                                            for path in tracked
                                                            if path.startswith("experiments/") and path.endswith(".py")]), "",
        "## Proofs and formalization", "", *inventory(tracked, "proofs/"), "",
        "## Protocols, domain reports and figures", "",
        *item_links([link(path) for path in tracked if path.startswith("research/") and path.endswith(".md")
                     and path != OUTPUT.relative_to(ROOT).as_posix()]), "",
        *inventory(tracked, "experiments/plots/"), "",
    ])


def main():
    tracked = sorted(path for path in
                     subprocess.check_output(("git", "-C", str(ROOT), "ls-files", "-z")).decode().split("\0")
                     if path and (ROOT / path).is_file())
    registry = json.loads((ROOT / "research/candidate_registry.json").read_text(encoding="utf-8"))["candidates"]
    log = (ROOT / "research/research_log.md").read_text(encoding="utf-8")
    current = OUTPUT.read_text(encoding="utf-8")
    introduction, separator, _ = current.partition(MARKER)
    if not separator:
        raise ValueError(f"{OUTPUT.name} is missing the evidence index marker")
    result = introduction + MARKER + "\n\n" + appendix(tracked, registry, log)
    OUTPUT.write_text(result.rstrip() + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
