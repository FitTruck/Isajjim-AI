"""Score plausible clothing crops using normalized post-NMS detections."""

import numpy as np


def _proposals(boxes, scores, pile):
    """Return candidate memberships and their anchor indices, without truth labels."""
    size = boxes[:, 2:] - boxes[:, :2]
    areas = size.prod(1)
    valid = np.flatnonzero(areas > 0)
    groups = {}

    def add(members):
        key = tuple(int(i) for i in members)
        if key and key not in groups:
            groups[key] = max(key, key=lambda j: (areas[j], scores[j], tuple(boxes[j])))

    # If pile evidence dominates, join neighboring fragments, but keep
    # spatially disconnected piles as separate choices.
    laundry = valid[pile[valid]]
    if len(laundry) and scores[laundry].sum() >= (2 / 3) * scores[valid].sum():
        remaining = set(laundry.tolist())
        while remaining:
            pending = [remaining.pop()]
            component = []
            while pending:
                j = pending.pop()
                component.append(j)
                if not remaining:
                    continue
                others = np.array(list(remaining))
                overlaps = np.minimum(boxes[others, 2:], boxes[j, 2:]) - np.maximum(
                    boxes[others, :2], boxes[j, :2]
                )
                slack = 0.25 * np.maximum(size[others], size[j])
                close = others[(overlaps >= -slack).all(1)].tolist()
                remaining.difference_update(close)
                pending.extend(close)
            add(sorted(component))
        return groups

    # A row filling the frame is often split into several narrow vertical
    # strips. A wide, shallow hanger detection may indicate the row's span.
    hanging = valid[~pile[valid]]
    tall = hanging[size[hanging, 1] >= 0.74]
    if len(tall):
        band = hanging[(size[hanging, 1] >= 0.70) | (size[hanging, 0] >= 0.75)]
        span = boxes[band, 2].max() - boxes[band, 0].min()
        if span >= 0.80 and scores[band].sum() >= 0.50 * scores[valid].sum():
            add(band)
            return groups

    for i in valid:
        add([i])
        overlap = np.minimum(boxes[:, 2:], boxes[i, 2:]) - np.maximum(
            boxes[:, :2], boxes[i, :2]
        )
        # Include boundary matches after normalizing pixel coordinates.
        aligned = overlap >= (0.55 - 1e-7) * np.maximum(size, size[i])
        near = overlap >= -(0.30 + 1e-7) * np.minimum(size, size[i])
        rail = aligned[:, 1] & near[:, 0]
        # Do not join two substantial adjacent closet sections.
        if not pile[i]:
            rail &= (np.minimum(size[:, 0], size[i, 0]) < 0.35) | (overlap[:, 0] > 0)
        together = rail | (pile & pile[i] & aligned[:, 0] & near[:, 1])
        eligible = (areas > 0) & (areas <= areas[i] * (1 + 1e-7))
        add(np.flatnonzero(eligible & together & (pile == pile[i])))
    # A pile may be detected as several disconnected pieces. Include its
    # enclosing crop, but let the ranker compare it with the individual ones.
    if (
        len(laundry)
        and scores[laundry].sum() >= 0.5 * scores[valid].sum()
        and (not len(hanging) or scores[hanging].max() < scores[laundry].max())
    ):
        add(valid)
    return groups


# Coefficients of a within-photo pairwise logistic regression.
# Five-fold validation used 156 photos. These scores order candidates,
# they do not estimate the probability that a box is correct.
_WEIGHTS = np.array(
    [
        2.7799361500925963,
        1.5462828218963935,
        6.2006774701486025,
        2.6697786845116376,
        3.9484877122756408,
        1.1303134285617373,
        -13.6919045687505,
        -7.029137579716514,
        2.8375290082159954,
        -4.745935309030906,
        11.276716867627647,
        -4.881955890301086,
        1.299063733975061,
        3.721886299547869,
        4.514303070960641,
        -2.4727861985889583,
        3.0795985393687046,
        -6.124186412396907,
        -12.298641053699379,
        2.3531623296510316,
    ]
)


def _alignment(crops, boxes, weights, raw_area):
    """Return support from aligned detections and support from other tiers."""
    height = crops[:, 3] - crops[:, 1]
    dims = boxes[:, 2:] - boxes[:, :2]
    inter = np.maximum(
        0,
        np.minimum(crops[:, None, 2:], boxes[None, :, 2:])
        - np.maximum(crops[:, None, :2], boxes[None, :, :2]),
    )
    support = inter.prod(2) / np.maximum(raw_area[None, :], 1e-12)
    level = inter[:, :, 1] / np.maximum(dims[None, :, 1], height[:, None])
    contained = support * weights[None, :]
    area = (crops[:, 2:] - crops[:, :2]).prod(1)
    fraction = raw_area[None, :] / area[:, None]
    enclosed = contained * np.minimum(1.0, fraction * 4)
    return np.column_stack(
        [
            (contained * level).sum(1) / weights.sum(),
            (contained * (1 - level)).sum(1) / weights.sum(),
            (enclosed * (1 - level)).max(1),
            (enclosed * level).max(1),
            (contained * fraction).sum(1),
        ]
    )


def choose_members(boxes, scores, pile):
    """Rank normalized boxes for one image with at least one valid detection."""
    groups = _proposals(boxes, scores, pile)
    if len(groups) == 1:
        return next(iter(groups.items()))
    members = list(groups)
    anchors = np.array(list(groups.values()))
    crops = np.array(
        [
            np.r_[boxes[list(ids), :2].min(0), boxes[list(ids), 2:].max(0)]
            for ids in members
        ]
    )
    sizes = crops[:, 2:] - crops[:, :2]
    area = sizes.prod(1)
    raw_area = (boxes[:, 2:] - boxes[:, :2]).prod(1)
    weights = np.maximum(scores - 0.20, 0.01) * (raw_area > 0)
    # Bound pairwise memory for a dense rack with many overlapping proposals.
    alignment = np.vstack(
        [
            _alignment(crops[i : i + 64], boxes, weights, raw_area)
            for i in range(0, len(crops), 64)
        ]
    )
    ratio = area / area.max()
    middle = 1 - np.abs(crops[:, :2] + crops[:, 2:] - 1)
    fraction = raw_area[anchors] / area
    features = np.column_stack(
        [
            scores[anchors],
            ratio,
            np.sqrt(ratio),
            middle,
            alignment[:, :2],
            sizes,
            fraction,
            np.sqrt(area),
            pile[anchors],
            (1 - fraction) * pile[anchors],
            scores[anchors] * np.sqrt(ratio),
            alignment[:, 2:],
            sizes[:, 1] / sizes.sum(1),
            scores[anchors] * (1 - fraction),
            np.sqrt(ratio) * pile[anchors],
        ]
    )
    rank = features @ _WEIGHTS
    # Break exact ties by geometry, independently of the incoming order.
    best = max(
        range(len(rank)), key=lambda j: (rank[j], scores[anchors[j]], tuple(crops[j]))
    )
    return members[best], int(anchors[best])
