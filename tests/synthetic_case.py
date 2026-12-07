"""Create a synthetic comparison with one affected sample and one control."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


PROGRAM = r"""
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (getenv("REPROBENCH_TEST_TOKEN") != NULL) {
        return 42;
    }

    for (int i = 1; i < argc; ++i) {
        long input = strtol(argv[i], NULL, 16);
        printf("%ld\n", input + (input == 5 ? OFFSET : 0));
    }
    return 0;
}
"""


def create_case(directory: Path) -> None:
    directory.mkdir(parents=True)
    registry = {"id": "synthetic-offset-v1", "unit": "counts", "input_bytes": 1, "revisions": {}}
    for name, offset in (("baseline", 2), ("candidate", 0)):
        source = PROGRAM.replace("OFFSET", str(offset)).encode()
        (directory / f"{name}.c").write_bytes(source)
        registry["revisions"][name] = {
            "version": f"offset-{offset}",
            "source_ref": "tests/synthetic_case.py",
            "sha256": sha256(source).hexdigest(),
        }

    case = {
        "template": registry["id"],
        "question": "Does changing the implementation remove the extra offset on the affected input?",
        "evidence": "Synthetic failure log: input 05 produced 7 counts where 5 were expected.",
        "samples": [
            {"id": "affected", "origin": "Synthetic input", "hex": "05",
             "expected": {"baseline": 7, "candidate": 5}},
            {"id": "control", "origin": "Synthetic input", "hex": "03",
             "expected": {"baseline": 3, "candidate": 3}},
        ],
    }
    for name, document in (("registry.json", registry), ("case.json", case)):
        (directory / name).write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New directory for the synthetic inputs and sources.")
    create_case(parser.parse_args().directory)
