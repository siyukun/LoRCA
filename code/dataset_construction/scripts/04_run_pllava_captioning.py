#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
from tqdm import tqdm


DEFAULT_PROMPT = (
    "Describe the visible characters, objects, actions, camera motion, and scene appearance "
    "in one concise sentence for animation video generation."
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run an existing PLLaVA inference entry point for every RGB clip. "
            "The command template must write a JSON file containing a 'caption' field."
        )
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-manifest", required=True)
    parser.add_argument(
        "--command-template",
        required=True,
        help=(
            "Shell-free command template with {video}, {output}, and {prompt} placeholders; "
            "example: python pllava_infer.py --video {video} --output {output} --prompt {prompt}"
        ),
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    captions: list[str] = []

    for _, row in tqdm(manifest.iterrows(), total=len(manifest), desc="Captioning clips"):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_json = Path(temp_dir) / "caption.json"
            formatted = args.command_template.format(
                video=shlex.quote(str(row["rgb_path"])),
                output=shlex.quote(str(output_json)),
                prompt=shlex.quote(args.prompt),
            )
            command = shlex.split(formatted)
            subprocess.run(command, check=True)
            if not output_json.is_file():
                raise RuntimeError(f"Caption command did not create {output_json}")
            payload = json.loads(output_json.read_text(encoding="utf-8"))
            caption = str(payload.get("caption", "")).strip()
            if not caption:
                raise RuntimeError(f"Empty caption for {row['sample_id']}")
            captions.append(caption.replace("\n", " "))

    manifest["caption"] = captions
    output = Path(args.output_manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output, index=False)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
