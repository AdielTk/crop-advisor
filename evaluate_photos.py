"""
Test the leaf photo classifier on real-world photos it has never seen.

Put the photos in folders named after what they show, for example:

    real_photos/
        corn_rust/          -> Corn (maize) - Common rust
        corn_healthy/       -> Corn (maize) - healthy
        tomato_late_blight/ -> Tomato - Late blight
        orange_healthy/     -> not a class the model knows

Then run, from the project folder:

    python evaluate_photos.py real_photos

Each folder name is matched to one of the model's 38 classes. A folder for a
crop or disease the model does not know (orange healthy, cassava, cocoa...) is
marked "unsupported": for those, the right behaviour is for the model to be
unsure (under the 70% confidence threshold), so that is what gets scored.

If a folder is matched wrongly or not at all, add it to MANUAL_LABELS below.

The results are printed and saved to evaluation_results.csv.
"""

import csv
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

from classify import CLASSES, CONF_THRESHOLD, classify_leaf

# Folder name -> exact class name, or "unsupported". Use this when the
# automatic matching gets a folder wrong. Example:
# MANUAL_LABELS = {"maize_spots": "Corn_(maize)___Cercospora_leaf_spot"}
MANUAL_LABELS = {}

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
UNSUPPORTED = "unsupported"

# Words too common to help tell crops or diseases apart.
IGNORE = {"leaf", "leaves", "disease", "diseased", "plant", "the", "of", "and",
          "including", "sour", "virus", "photo", "photos", "img", "images"}


def words(text):
    return {w for w in re.findall(r"[a-z]+", text.lower())
            if w not in IGNORE and len(w) >= 3}


def mentions(folder, word):
    """True if the folder name contains the word. Works with joined words
    ("tomatoearly"), plurals ("tomatoes") and a missing last letter ("tomat")."""
    letters = re.sub(r"[^a-z]", "", folder.lower())
    if word in letters:
        return True
    return any(len(part) >= 4 and word.startswith(part)
               for part in re.findall(r"[a-z]+", folder.lower()))


def match_folder(folder):
    """Return the class a folder name means, None if unclear, or UNSUPPORTED."""
    if folder in MANUAL_LABELS:
        return MANUAL_LABELS[folder]

    # Only classes for the crop the folder names.
    candidates = []
    for name in CLASSES:
        crop, _, disease = name.partition("___")
        crop_words = words(crop)
        if any(mentions(folder, w) for w in crop_words):
            candidates.append((name, words(disease) - crop_words))
    if not candidates:
        return UNSUPPORTED

    if mentions(folder, "healthy"):
        healthy = [n for n, d in candidates if "healthy" in d]
        return healthy[0] if healthy else UNSUPPORTED

    # The disease that shares the most words with the folder name.
    scored = sorted(((sum(mentions(folder, w) for w in d), n)
                     for n, d in candidates if "healthy" not in d), reverse=True)
    if not scored or scored[0][0] == 0:
        return UNSUPPORTED
    if len(scored) > 1 and scored[0][0] == scored[1][0]:
        return None  # a tie: needs MANUAL_LABELS
    return scored[0][1]


def pretty(name):
    if name == UNSUPPORTED:
        return "not a class the model knows"
    crop, _, disease = name.partition("___")
    return f"{crop.replace('_', ' ')} - {disease.replace('_', ' ').strip()}"


def main(photo_dir):
    root = Path(photo_dir)
    if not root.is_dir():
        sys.exit(f"Folder not found: {root}")

    folders = sorted(p for p in root.iterdir() if p.is_dir())
    if not folders:
        sys.exit(f"No subfolders in {root}. Put each label's photos in its own folder.")

    print("How each folder was matched:")
    labels, unmatched = {}, []
    for f in folders:
        label = match_folder(f.name)
        if label is None:
            unmatched.append(f.name)
            print(f"  {f.name:<30} -> ??? (unclear: add it to MANUAL_LABELS)")
        else:
            labels[f] = label
            print(f"  {f.name:<30} -> {pretty(label)}")
    if unmatched:
        print("\nSkipping the unclear folders above.")
    print("Check these matches before trusting the results.\n")

    rows = []
    for folder, expected in labels.items():
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in IMAGE_TYPES:
                continue
            try:
                with Image.open(path) as img:
                    results = classify_leaf(img, top_k=3)
            except Exception as e:
                print(f"  Could not read {path.name}: {e}")
                continue
            top = results[0]
            predicted = next(c for c in CLASSES
                             if pretty(c) == f"{top['crop']} - {top['disease']}")
            top3 = [next(c for c in CLASSES
                         if pretty(c) == f"{r['crop']} - {r['disease']}")
                    for r in results]
            # "Unsure" also covers the model answering "Other" (not a plant it knows)
            unsure = top["confidence"] < CONF_THRESHOLD or top["crop"] == "Other"
            if expected == UNSUPPORTED:
                correct, in_top3 = unsure, unsure
            else:
                correct, in_top3 = predicted == expected, expected in top3
            rows.append({
                "file": path.name,
                "folder": folder.name,
                "expected": pretty(expected),
                "predicted": pretty(predicted),
                "confidence": top["confidence"],
                "unsure": unsure,
                "correct": correct,
                "in_top3": in_top3,
                "supported": expected != UNSUPPORTED,
            })

    if not rows:
        sys.exit("No photos were tested.")

    report(rows)
    print(f"\nModel tested: {os.environ.get('CROP_MODEL', 'models/plant_resnet18_ft.pth')}")

    out = Path("evaluation_results.csv")
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nEvery photo's result is saved in {out}")


def report(rows):
    supported = [r for r in rows if r["supported"]]
    unsupported = [r for r in rows if not r["supported"]]
    pct = lambda a, b: f"{a}/{b} ({a / b:.0%})" if b else "0/0"
    t = f"{CONF_THRESHOLD:.0%}"

    print("=" * 60)
    print(f"RESULTS ON {len(rows)} REAL-WORLD PHOTOS")
    print("=" * 60)
    if supported:
        right = [r for r in supported if r["correct"]]
        wrong = [r for r in supported if not r["correct"]]
        print(f"Crops and diseases the model knows ({len(supported)} photos):")
        print(f"  Top answer correct:        {pct(len(right), len(supported))}")
        print(f"  Correct answer in top 3:   {pct(sum(r['in_top3'] for r in supported), len(supported))}")
        print(f"  Wrong, but flagged unsure: {pct(sum(r['unsure'] for r in wrong), len(wrong))}"
              f"  <- the {t} check caught these")
        print(f"  Wrong AND confident:       {pct(sum(not r['unsure'] for r in wrong), len(wrong))}"
              f"  <- the dangerous ones")
        print(f"  Right, but flagged unsure: {pct(sum(r['unsure'] for r in right), len(right))}")
    if unsupported:
        print(f"\nPlants the model does NOT know ({len(unsupported)} photos):")
        print(f"  Correctly unsure (<{t}):   {pct(sum(r['unsure'] for r in unsupported), len(unsupported))}")
        print(f"  Confidently wrong:         {pct(sum(not r['unsure'] for r in unsupported), len(unsupported))}")

    print("\nBy folder:")
    by_folder = defaultdict(list)
    for r in rows:
        by_folder[r["folder"]].append(r)
    for name, rs in sorted(by_folder.items()):
        print(f"  {name:<30} {pct(sum(r['correct'] for r in rs), len(rs))}")

    mistakes = [r for r in rows if not r["correct"]]
    if mistakes:
        print("\nMistakes:")
        for r in sorted(mistakes, key=lambda r: -r["confidence"]):
            flag = "unsure" if r["unsure"] else "CONFIDENT"
            print(f"  {r['folder']}/{r['file'][:45]}")
            print(f"      expected {r['expected']}")
            print(f"      got      {r['predicted']} ({r['confidence']:.0%}, {flag})")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python evaluate_photos.py path/to/photo/folders")
    main(sys.argv[1])
