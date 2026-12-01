#!/usr/bin/env python3
"""Extract SVG text snippets and their native x/y anchors into per-image JSON."""

import argparse
import json
import math
import re
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image


TEXT_TAGS = {"text", "tspan", "textPath"}
NUMBER_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?")


def local_name(tag):
    return tag.rsplit("}", 1)[-1]


def _first_number(value):
    if value is None:
        return None
    match = NUMBER_RE.search(value)
    if not match:
        return None
    result = float(match.group())
    if not math.isfinite(result):
        return None
    return result


def parse_svg_text_points(svg_source, image_width, image_height):
    """Parse bytes/path/string and retain each text tag's own SVG x/y values.

    Parent transforms are deliberately not applied. If a nested text tag omits
    x/y, the nearest ancestor text tag's anchor is inherited so its text is not
    lost. The original anchor numbers remain in the returned JSON.
    """
    if isinstance(svg_source, bytes):
        root = ET.fromstring(svg_source)
    elif isinstance(svg_source, Path):
        root = ET.parse(svg_source).getroot()
    elif isinstance(svg_source, str) and svg_source.lstrip().startswith("<"):
        root = ET.fromstring(svg_source)
    else:
        root = ET.parse(svg_source).getroot()

    view_box = root.attrib.get("viewBox")
    if view_box:
        values = [_first_number(part) for part in re.split(r"[\s,]+", view_box.strip())]
        if len(values) != 4 or any(value is None for value in values):
            raise ValueError(f"Invalid SVG viewBox: {view_box!r}")
        view_box = values
    else:
        view_box = [0.0, 0.0,
                    _first_number(root.attrib.get("width")) or float(image_width),
                    _first_number(root.attrib.get("height")) or float(image_height)]

    annotations = []

    def text_subtree(element, inherited_x=None, inherited_y=None):
        """Collect positioned text runs in document order for one text root."""
        runs = []

        def walk(node, anchor_x, anchor_y, x_source, y_source):
            tag = local_name(node.tag)
            if tag in TEXT_TAGS:
                own_x = _first_number(node.attrib.get("x"))
                own_y = _first_number(node.attrib.get("y"))
                if own_x is not None:
                    anchor_x, x_source = own_x, "element"
                if own_y is not None:
                    anchor_y, y_source = own_y, "element"
                current_tag = tag
            else:
                current_tag = local_name(element.tag)

            if node.text and node.text.strip():
                runs.append((node.text, anchor_x, anchor_y, current_tag,
                             x_source, y_source))
            for child in node:
                walk(child, anchor_x, anchor_y, x_source, y_source)
                if child.tail and child.tail.strip():
                    runs.append((child.tail, anchor_x, anchor_y, current_tag,
                                 x_source, y_source))

        walk(element, inherited_x, inherited_y,
             "inherited" if inherited_x is not None else "missing",
             "inherited" if inherited_y is not None else "missing")
        merged = []
        for content, x, y, tag, x_source, y_source in runs:
            if merged and merged[-1]["x"] == x and merged[-1]["y"] == y:
                merged[-1]["text"] += content
            else:
                merged.append({"text": content, "x": x, "y": y, "source_tag": tag,
                               "x_source": x_source, "y_source": y_source})
        return merged

    # Find text roots and process each subtree once, preserving parent anchors.
    def find_roots(element, in_text=False, inherited_x=None, inherited_y=None):
        tag = local_name(element.tag)
        is_text = tag in TEXT_TAGS
        own_x = _first_number(element.attrib.get("x")) if is_text else None
        own_y = _first_number(element.attrib.get("y")) if is_text else None
        anchor_x = own_x if own_x is not None else inherited_x
        anchor_y = own_y if own_y is not None else inherited_y
        if is_text and not in_text:
            for item in text_subtree(element, inherited_x, inherited_y):
                item["text"] = " ".join(item["text"].split())
                if item["text"]:
                    item["has_coordinates"] = item["x"] is not None and item["y"] is not None
                    annotations.append(item)
            return
        for child in element:
            find_roots(child, in_text or is_text, anchor_x, anchor_y)

    find_roots(root)
    return {
        "image_width": int(image_width),
        "image_height": int(image_height),
        "svg_viewBox": view_box,
        "coordinate_space": "svg_native",
        "anchor_definition": "SVG text insertion anchor; x/y are copied from SVG attributes; transforms are not applied",
        "annotations": annotations,
    }


def export_split(svg_dir, png_dir, output_dir):
    svg_dir, png_dir, output_dir = Path(svg_dir), Path(png_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"svg_files": 0, "with_text": 0, "text_entries": 0,
               "missing_coordinates": 0, "missing_png": [], "parse_errors": []}
    for svg_path in sorted(svg_dir.glob("*.svg")):
        summary["svg_files"] += 1
        png_path = png_dir / f"{svg_path.stem}.png"
        if not png_path.is_file():
            summary["missing_png"].append(svg_path.name)
            continue
        try:
            with Image.open(png_path) as image:
                width, height = image.size
            data = parse_svg_text_points(svg_path, width, height)
            data["image"] = png_path.name
            data["source_svg"] = svg_path.name
            out_path = output_dir / f"{svg_path.stem}.json"
            out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                                encoding="utf-8")
            count = len(data["annotations"])
            summary["with_text"] += count > 0
            summary["text_entries"] += count
            summary["missing_coordinates"] += sum(not a["has_coordinates"]
                                                   for a in data["annotations"])
        except (ET.ParseError, OSError, ValueError) as exc:
            summary["parse_errors"].append({"file": svg_path.name, "error": str(exc)})
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svg-dir", type=Path, required=True)
    parser.add_argument("--png-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = export_split(args.svg_dir, args.png_dir, args.out_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["parse_errors"] or summary["missing_png"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
