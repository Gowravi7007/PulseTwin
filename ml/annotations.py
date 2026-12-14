"""Rhythm labels from PhysioNet aux notes and VF bracket symbols.

Unknown labels (including VFL, ventricular flutter) are dropped, never forced.
"""

# Exact rhythm names we accept. Ventricular flutter (VFL) is intentionally absent.
RHYTHM_MAP = {
    "N": "Normal",
    "NSR": "Normal",
    "SBR": "Normal",
    "VT": "VT",
    "VF": "VF",
    "VFIB": "VF",
}


def clean_aux(aux):
    if aux is None:
        return ""
    text = str(aux).replace("\x00", "").strip()
    if not text.startswith("("):
        return ""
    token = text[1:].split()[0].strip()
    return token


def map_rhythm(aux):
    return RHYTHM_MAP.get(clean_aux(aux))


def rhythm_changes(samples, aux_notes, symbols=None):
    """List of (sample_index, label) for annotations that name a known rhythm or boundary."""
    changes = []
    if symbols is None:
        symbols = [""] * len(samples)
    for sample, aux, sym in zip(samples, aux_notes, symbols):
        label = map_rhythm(aux)
        if label is not None:
            changes.append((int(sample), label))
            continue
        token = clean_aux(aux)
        if token:
            changes.append((int(sample), None))
            continue
        if sym == "[":
            changes.append((int(sample), "VF"))
        elif sym == "]":
            changes.append((int(sample), None))
        elif sym == "~":
            # Signal-quality marker affects only the window containing it, not subsequent rhythm state.
            changes.append((int(sample), "NOISE_MARKER"))
    return changes


def label_window(changes, start, end):
    """Label of a pure window, or None if unlabelled or spanning a rhythm/noise boundary."""
    if not changes:
        return None
    s_i, e_i = int(start), int(end)
    mid = (s_i + e_i) // 2
    current = None
    for sample, label in changes:
        if label == "NOISE_MARKER":
            if s_i <= sample <= e_i:
                return None
            continue
        if s_i < sample < e_i:
            # Drop windows that cross a rhythm change boundary.
            return None
        if sample <= mid:
            current = label
    return current


def split_records(record_ids, test_fraction, seed):
    """Hold out whole records. No record id appears on both sides."""
    ids = sorted(set(record_ids))
    if len(ids) < 2:
        return list(ids), []
    import random
    rng = random.Random(seed)
    order = list(ids)
    rng.shuffle(order)
    n_test = max(1, int(round(len(order) * test_fraction)))
    n_test = min(n_test, len(order) - 1)
    test = sorted(order[:n_test])
    train = sorted(order[n_test:])
    return train, test
